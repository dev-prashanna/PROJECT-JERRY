package org.jerry.phonecamera;

import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.security.SecureRandom;
import java.util.*;
import java.util.concurrent.*;

/** Small bounded HTTP server. Only the latest JPEG is retained. */
public final class StreamServer implements Closeable {
    public interface Controls {
        String status();
        String torch(boolean enabled) throws Exception;
        String play(byte[] wav) throws Exception;
        String stopAudio() throws Exception;
        String location(boolean enabled) throws Exception;
        default String face(String json) throws Exception { throw new UnsupportedOperationException("Update the phone app"); }
        default String speech(byte[] packet) throws Exception { throw new UnsupportedOperationException("Update the phone app"); }
    }
    private final Controls controls;
    private final ServerSocket listener;
    private final ExecutorService workers = new ThreadPoolExecutor(4, 4, 0L,
        TimeUnit.MILLISECONDS, new ArrayBlockingQueue<Runnable>(4));
    private final Set<Socket> sockets = Collections.synchronizedSet(new HashSet<Socket>());
    private final Object frames = new Object();
    private volatile boolean running = true;
    private byte[] jpeg;
    private long sequence;
    private long fpsStart, fpsFrames, lastPublished;
    private double fps;
    public final String token;

    public StreamServer(int port) throws IOException {
        this(port, null);
    }
    public StreamServer(int port, Controls controls) throws IOException {
        this.controls = controls;
        byte[] random = new byte[16];
        new SecureRandom().nextBytes(random);
        StringBuilder value = new StringBuilder();
        for (byte b : random) value.append(String.format(Locale.US, "%02x", b & 255));
        token = value.toString();
        listener = new ServerSocket();
        listener.setReuseAddress(true);
        listener.bind(new InetSocketAddress(port));
        new Thread(new Runnable() { public void run() { accept(); } }, "camera-http").start();
    }
    public int port() { return listener.getLocalPort(); }
    public void publish(byte[] image) {
        synchronized (frames) {
            long now = System.nanoTime();
            if (fpsStart == 0) fpsStart = now;
            else fpsFrames++;
            long elapsed = now - fpsStart;
            if (elapsed >= 1000000000L) {
                fps = fpsFrames * 1000000000.0 / elapsed;
                fpsStart = now; fpsFrames = 0;
            }
            jpeg = image; sequence++; lastPublished = now; frames.notifyAll();
        }
    }
    private void accept() {
        while (running) {
            Socket socket = null;
            try {
                socket = listener.accept();
                socket.setSoTimeout(5000);
                socket.setTcpNoDelay(true);
                // Keep slow clients from accumulating seconds of old video.
                socket.setSendBufferSize(32 * 1024);
                sockets.add(socket);
                final Socket client = socket;
                workers.execute(new Runnable() { public void run() { serve(client); } });
            } catch (IOException | RejectedExecutionException e) {
                if (socket != null) { sockets.remove(socket); try { socket.close(); } catch (IOException ignored) {} }
            }
        }
    }
    private void serve(Socket socket) {
        try {
            InputStream in = socket.getInputStream();
            ByteArrayOutputStream request = new ByteArrayOutputStream();
            int tail = 0;
            while (request.size() < 8192) {
                int b = in.read();
                if (b < 0) return;
                request.write(b);
                tail = (tail << 8) | b;
                if (tail == 0x0d0a0d0a) break;
            }
            String[] first = new String(request.toByteArray(), StandardCharsets.US_ASCII).split("\r\n", 2)[0].split(" ");
            OutputStream out = new BufferedOutputStream(socket.getOutputStream(), 64 * 1024);
            if (first.length != 3) { reply(out, "400 Bad Request", "text/plain", new byte[0]); return; }
            String base = "/" + token + "/";
            String path = first[1];
            if (!path.startsWith(base)) { reply(out, "404 Not Found", "text/plain", "Use the full link shown on your phone.".getBytes(StandardCharsets.UTF_8)); return; }
            String route = path.substring(base.length());
            boolean mutation = route.equals("face") || route.equals("speech") || route.equals("torch/on") || route.equals("torch/off") || route.equals("audio") || route.equals("audio/stop") || route.equals("location/on") || route.equals("location/off");
            if (!(mutation ? "POST" : "GET").equals(first[0])) {
                reply(out, "405 Method Not Allowed", "text/plain", new byte[0]); return;
            }
            if (mutation || route.equals("controls")) {
                if (controls == null) { reply(out, "501 Not Implemented", "text/plain", "Phone controls unavailable".getBytes(StandardCharsets.UTF_8)); return; }
                // Browser pages cannot mutate the phone through cross-origin forms.
                // Desktop clients send this header; no CORS permissions are granted.
                String requestText = new String(request.toByteArray(), StandardCharsets.US_ASCII);
                Map<String, String> headers = new HashMap<>();
                for (String line : requestText.split("\r\n")) {
                    int colon = line.indexOf(':');
                    if (colon > 0) headers.put(line.substring(0, colon).toLowerCase(Locale.US), line.substring(colon + 1).trim());
                }
                if (mutation && !"1".equals(headers.get("x-jerry-control"))) {
                    reply(out, "403 Forbidden", "text/plain", new byte[0]); return;
                }
                try {
                    String result;
                    if (route.equals("controls")) result = controls.status();
                    else if (route.startsWith("torch/")) result = controls.torch(route.endsWith("/on"));
                    else if (route.startsWith("location/")) result = controls.location(route.endsWith("/on"));
                    else if (route.equals("audio/stop")) result = controls.stopAudio();
                    else {
                        int length;
                        try { length = Integer.parseInt(headers.containsKey("content-length") ? headers.get("content-length") : "0"); }
                        catch (NumberFormatException invalid) { length = 0; }
                        int minimum = route.equals("face") ? 2 : 44;
                        int maximum = route.equals("face") ? 4096 : route.equals("speech") ? 9 * 1024 * 1024 : 8 * 1024 * 1024;
                        if (length < minimum || length > maximum || headers.containsKey("transfer-encoding")) {
                            reply(out, "413 Payload Too Large", "text/plain", new byte[0]); return;
                        }
                        String expectedType = route.equals("face") ? "application/json" : route.equals("speech") ? "application/x-jerry-speech" : "audio/wav";
                        if (!expectedType.equals(headers.get("content-type"))) {
                            reply(out, "415 Unsupported Media Type", "text/plain", new byte[0]); return;
                        }
                        byte[] wav = new byte[length];
                        int offset = 0;
                        while (offset < length) {
                            int read = in.read(wav, offset, length - offset);
                            if (read < 0) throw new EOFException("Incomplete audio upload");
                            offset += read;
                        }
                        if (route.equals("face")) result = controls.face(new String(wav, StandardCharsets.UTF_8));
                        else if (route.equals("speech")) result = controls.speech(wav);
                        else result = controls.play(wav);
                    }
                    reply(out, "200 OK", "application/json", result.getBytes(StandardCharsets.UTF_8));
                } catch (Exception failure) {
                    System.err.println("Jerry phone control failed: " + failure.getClass().getSimpleName() + ": " + failure.getMessage());
                    reply(out, "409 Conflict", "text/plain", "Phone control failed; check phone capability and retry.".getBytes(StandardCharsets.UTF_8));
                }
                return;
            }
            if (route.equals("stream")) {
                write(out, "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=jerryframe\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n");
                long seen = -1;
                while (running) {
                    byte[] image;
                    synchronized (frames) {
                        while (running && (jpeg == null || sequence == seen)) frames.wait(2000);
                        if (!running) break;
                        image = jpeg; seen = sequence;
                    }
                    write(out, "--jerryframe\r\nContent-Type: image/jpeg\r\nContent-Length: " + image.length + "\r\n\r\n");
                    out.write(image); write(out, "\r\n"); out.flush();
                }
            } else if (route.equals("capture")) {
                byte[] image;
                synchronized (frames) { image = jpeg; }
                reply(out, image == null ? "503 Service Unavailable" : "200 OK", image == null ? "text/plain" : "image/jpeg", image == null ? "Waiting for camera".getBytes(StandardCharsets.UTF_8) : image);
            } else if (route.equals("status")) {
                String body;
                synchronized (frames) {
                    double currentFps = System.nanoTime() - lastPublished < 2000000000L ? fps : 0;
                    body = String.format(Locale.US, "{\"camera\":%s,\"frames\":%d,\"fps\":%.1f,\"frame_bytes\":%d}", jpeg != null, sequence, currentFps, jpeg == null ? 0 : jpeg.length);
                }
                reply(out, "200 OK", "application/json", body.getBytes(StandardCharsets.UTF_8));
            } else if (route.isEmpty()) {
                String html = "<!doctype html><meta name='viewport' content='width=device-width'><title>Jerry Phone Camera</title><style>body{margin:0;background:#101820;color:#eee;font-family:system-ui;text-align:center}img{max-width:100%;max-height:80vh}a{color:#70dcc4}</style><h1>Jerry Phone Camera</h1><img src='stream'><p><a href='capture'>Snapshot</a> · <a href='status'>Status</a></p><p>Stop streaming from your phone when finished.</p>";
                reply(out, "200 OK", "text/html; charset=utf-8", html.getBytes(StandardCharsets.UTF_8));
            } else reply(out, "404 Not Found", "text/plain", new byte[0]);
        } catch (IOException | InterruptedException ignored) {
        } finally { sockets.remove(socket); try { socket.close(); } catch (IOException ignored) {} }
    }
    private static void write(OutputStream out, String value) throws IOException { out.write(value.getBytes(StandardCharsets.US_ASCII)); }
    private static void reply(OutputStream out, String code, String type, byte[] body) throws IOException {
        write(out, "HTTP/1.1 " + code + "\r\nContent-Type: " + type + "\r\nContent-Length: " + body.length + "\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n");
        out.write(body); out.flush();
    }
    public void close() {
        running = false;
        try { listener.close(); } catch (IOException ignored) {}
        synchronized (frames) { frames.notifyAll(); }
        synchronized (sockets) { for (Socket s : sockets) try { s.close(); } catch (IOException ignored) {} }
        workers.shutdownNow();
    }
}
