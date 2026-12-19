package org.jerry.phonecamera;

import android.app.*;
import android.content.*;
import android.content.pm.ServiceInfo;
import android.graphics.*;
import android.hardware.Camera;
import android.net.wifi.WifiManager;
import android.opengl.EGL14;
import android.opengl.EGLConfig;
import android.opengl.EGLContext;
import android.opengl.EGLDisplay;
import android.opengl.EGLSurface;
import android.opengl.GLES20;
import android.os.*;
import android.view.WindowManager;
import java.io.*;
import java.net.*;
import java.util.*;
import java.util.concurrent.*;

/** Owns capture independently of the activity and its preview surface. */
@SuppressWarnings("deprecation")
public final class CameraService extends Service {
    public static final String STOP = "org.jerry.phonecamera.STOP";
    private final IBinder binder = new LocalBinder();
    public final class LocalBinder extends Binder { public CameraService service() { return CameraService.this; } }
    private HandlerThread thread;
    private Handler worker;
    private final Handler main = new Handler(Looper.getMainLooper());
    private Camera camera;
    private SurfaceTexture texture;
    private EGLDisplay display = EGL14.EGL_NO_DISPLAY;
    private EGLContext context = EGL14.EGL_NO_CONTEXT;
    private EGLSurface surface = EGL14.EGL_NO_SURFACE;
    private StreamServer server;
    private volatile PhoneControls controls;
    private final FaceState face = new FaceState();
    private volatile String cameraFacing = "front";
    public FaceState.Frame faceFrame() { PhoneControls active = controls; return active == null ? face.frame(0, false) : active.faceFrame(); }
    public void stopSpeaking() { PhoneControls active = controls; if (active != null) active.stopAudio(); }
    public void faceCommand(org.json.JSONObject command) throws org.json.JSONException { face.command(command); }
    private PhoneLocation location;
    private volatile boolean torchAvailable, torchOn;
    private PowerManager.WakeLock cpu;
    private WifiManager.WifiLock wifi;
    private volatile boolean streaming, starting;
    private volatile String message = "Ready. Tap Start streaming.", url;
    private volatile byte[] latest;
    private volatile int generation;
    public boolean isStreaming() { return streaming || starting; }
    public String message() { return message; }
    public String url() { return url; }
    public byte[] frame() { return latest; }

    @Override public void onCreate() {
        super.onCreate();
        location = new PhoneLocation(this);
        thread = new HandlerThread("camera-capture"); thread.start(); worker = new Handler(thread.getLooper());
        if (Build.VERSION.SDK_INT >= 26) {
            NotificationChannel channel = new NotificationChannel("camera", "Camera streaming", NotificationManager.IMPORTANCE_LOW);
            channel.setDescription("Shows when Jerry is using your camera to stream video.");
            getSystemService(NotificationManager.class).createNotificationChannel(channel);
        }
    }
    @Override public IBinder onBind(Intent intent) { return binder; }
    @Override public int onStartCommand(Intent intent, int flags, int id) {
        if (intent != null && STOP.equals(intent.getAction())) { requestStop(); return START_NOT_STICKY; }
        if (isStreaming()) return START_NOT_STICKY;
        try {
            Notification notification = notification();
            if (Build.VERSION.SDK_INT >= 29) startForeground(1, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA | ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK);
            else startForeground(1, notification);
            starting = true; message = "Starting camera…";
            final int session = ++generation;
            int degrees = ((WindowManager)getSystemService(WINDOW_SERVICE)).getDefaultDisplay().getRotation() * 90;
            worker.post(() -> { if (session == generation) startCamera(degrees, session); });
        } catch (RuntimeException e) { message = "Could not start streaming: " + e.getMessage(); requestStop(); }
        return START_NOT_STICKY;
    }
    private Notification notification() {
        int immutable = PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE;
        PendingIntent open = PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class), immutable);
        PendingIntent stop = PendingIntent.getService(this, 1, new Intent(this, CameraService.class).setAction(STOP), immutable);
        Notification.Builder builder = Build.VERSION.SDK_INT >= 26 ? new Notification.Builder(this, "camera") : new Notification.Builder(this);
        return builder.setSmallIcon(android.R.drawable.ic_menu_camera).setContentTitle("Jerry camera is streaming")
            .setContentText("Video continues in the background. Tap to open.")
            .setContentIntent(open).setOngoing(true).setCategory(Notification.CATEGORY_SERVICE)
            .addAction(android.R.drawable.ic_media_pause, "Stop streaming", stop).build();
    }
    private void startCamera(int degrees, int session) {
        try {
            cpu = ((PowerManager)getSystemService(POWER_SERVICE)).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Jerry:CameraStream"); cpu.acquire();
            WifiManager manager = (WifiManager)getApplicationContext().getSystemService(WIFI_SERVICE);
            if (manager != null) { wifi = manager.createWifiLock(WifiManager.WIFI_MODE_FULL_HIGH_PERF, "Jerry:CameraStream"); wifi.acquire(); }
            String selected = getSharedPreferences("jerry", MODE_PRIVATE).getString("camera", "front");
            int desired = selected.equals("rear") ? Camera.CameraInfo.CAMERA_FACING_BACK : Camera.CameraInfo.CAMERA_FACING_FRONT;
            int cameraId = -1;
            Camera.CameraInfo info = new Camera.CameraInfo();
            for (int i = 0; i < Camera.getNumberOfCameras(); i++) {
                Camera.getCameraInfo(i, info);
                if (info.facing == desired) { cameraId = i; break; }
            }
            if (cameraId < 0) throw new IOException("Selected " + selected + " camera is unavailable. Choose another camera in controls.");
            Camera.getCameraInfo(cameraId, info);
            cameraFacing = selected;
            camera = Camera.open(cameraId);
            Camera.Parameters params = camera.getParameters();
            Camera.Size best = null;
            for (Camera.Size size : params.getSupportedPreviewSizes())
                if (best == null || Math.abs(size.width - 640) + Math.abs(size.height - 480) < Math.abs(best.width - 640) + Math.abs(best.height - 480)) best = size;
            final int width = best.width, height = best.height;
            params.setPreviewSize(width, height); params.setPreviewFormat(ImageFormat.NV21);
            // Use an advertised mode near 30 FPS; never invent an unsupported range.
            int[] fps = null;
            for (int[] range : params.getSupportedPreviewFpsRange()) {
                int score = Math.abs(range[1] - 30000) * 4 + Math.abs(range[0] - 30000);
                if (fps == null || score < Math.abs(fps[1] - 30000) * 4 + Math.abs(fps[0] - 30000)) fps = range;
            }
            if (fps != null) params.setPreviewFpsRange(fps[0], fps[1]);
            params.setRecordingHint(true);
            List<String> focus = params.getSupportedFocusModes();
            if (focus != null && focus.contains(Camera.Parameters.FOCUS_MODE_CONTINUOUS_VIDEO)) params.setFocusMode(Camera.Parameters.FOCUS_MODE_CONTINUOUS_VIDEO);
            camera.setParameters(params);
            List<String> modes = params.getSupportedFlashModes();
            torchAvailable = modes != null && modes.contains(Camera.Parameters.FLASH_MODE_TORCH)
                && modes.contains(Camera.Parameters.FLASH_MODE_OFF);
            torchOn = false;
            // Raw front-camera buffers are unmirrored. Front sensor rotation uses
            // the opposite display sign; do not apply selfie-preview mirroring.
            final int rotation = (info.orientation + (info.facing == Camera.CameraInfo.CAMERA_FACING_FRONT ? degrees : -degrees) + 360) % 360;
            createSurface(width, height);
            camera.setPreviewTexture(texture);
            controls = new PhoneControls(this, new PhoneControls.Torch() {
                public boolean available() { return torchAvailable; }
                public boolean enabled() { return torchOn; }
                public void set(boolean on) throws Exception {
                    FutureTask<Void> task = new FutureTask<>(() -> {
                        if (camera == null || !torchAvailable) throw new IllegalStateException("Flashlight unavailable");
                        Camera.Parameters current = camera.getParameters();
                        current.setFlashMode(on ? Camera.Parameters.FLASH_MODE_TORCH : Camera.Parameters.FLASH_MODE_OFF);
                        camera.setParameters(current);
                        torchOn = Camera.Parameters.FLASH_MODE_TORCH.equals(camera.getParameters().getFlashMode());
                        return null;
                    });
                    worker.post(task);
                    try { task.get(3, TimeUnit.SECONDS); } finally { task.cancel(false); }
                }
            }, new PhoneControls.Location() {
                public org.json.JSONObject status() { return location.status(); }
                public void set(boolean enabled) throws Exception {
                    FutureTask<Void> task = new FutureTask<>(() -> { setLocation(enabled); return null; });
                    main.post(task);
                    try { task.get(3, TimeUnit.SECONDS); } finally { task.cancel(false); }
                }
            }, face, cameraFacing);
            server = new StreamServer(8080, controls);
            final ByteArrayOutputStream bytes = new ByteArrayOutputStream(64 * 1024);
            camera.setErrorCallback((code, source) -> fail("Camera interrupted (" + code + "). Open the app to restart."));
            camera.setPreviewCallbackWithBuffer((data, source) -> {
                try {
                    if (server != null) {
                        bytes.reset();
                        new YuvImage(data, ImageFormat.NV21, width, height, null).compressToJpeg(new Rect(0, 0, width, height), 65, bytes);
                        byte[] jpeg = bytes.toByteArray();
                        if (rotation != 0) {
                            Bitmap raw = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.length);
                            Matrix matrix = new Matrix(); matrix.postRotate(rotation);
                            Bitmap upright = Bitmap.createBitmap(raw, 0, 0, raw.getWidth(), raw.getHeight(), matrix, false);
                            bytes.reset(); upright.compress(Bitmap.CompressFormat.JPEG, 65, bytes); jpeg = bytes.toByteArray();
                            if (upright != raw) upright.recycle(); raw.recycle();
                        }
                        latest = jpeg; server.publish(jpeg);
                    }
                } catch (RuntimeException e) { fail("Capture failed: " + e.getMessage()); }
                finally { if (camera == source) source.addCallbackBuffer(data); }
            });
            for (int i = 0; i < 3; i++) camera.addCallbackBuffer(new byte[width * height * 3 / 2]);
            camera.startPreview();
            if (session != generation) { releaseCamera(); return; }
            String address = localAddress();
            url = address == null ? null : "http://" + address + ":8080/" + server.token + "/";
            streaming = true; starting = false;
            message = url == null ? "Streaming. No Wi-Fi address found; connect to Wi-Fi and restart." : "Camera: " + cameraFacing + " · Open on your PC:\n" + url;
        } catch (Exception e) {
            if (session == generation) fail("Could not start camera: " + e.getMessage());
            else releaseCamera();
        }
    }
    // Drain a service-owned GL surface even when no activity or display is visible.
    private void createSurface(int width, int height) throws IOException {
        display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
        int[] versions = new int[2];
        if (!EGL14.eglInitialize(display, versions, 0, versions, 1)) throw new IOException("EGL initialization failed");
        EGLConfig[] configs = new EGLConfig[1]; int[] count = new int[1];
        int[] attributes = { EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT, EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT, EGL14.EGL_NONE };
        if (!EGL14.eglChooseConfig(display, attributes, 0, configs, 0, 1, count, 0) || count[0] == 0) throw new IOException("No camera surface configuration");
        context = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT, new int[]{EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE}, 0);
        surface = EGL14.eglCreatePbufferSurface(display, configs[0], new int[]{EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE}, 0);
        if (!EGL14.eglMakeCurrent(display, surface, surface, context)) throw new IOException("Camera surface creation failed");
        int[] names = new int[1]; GLES20.glGenTextures(1, names, 0);
        texture = new SurfaceTexture(names[0]); texture.setDefaultBufferSize(width, height);
        texture.setOnFrameAvailableListener(t -> { if (texture == t) { try { t.updateTexImage(); } catch (RuntimeException e) { fail("Camera surface lost. Open the app to restart."); } } }, worker);
    }
    private String localAddress() throws SocketException {
        String fallback = null;
        for (NetworkInterface nic : Collections.list(NetworkInterface.getNetworkInterfaces())) {
            if (!nic.isUp() || nic.isLoopback()) continue;
            for (InetAddress address : Collections.list(nic.getInetAddresses()))
                if (address instanceof Inet4Address && !address.isLoopbackAddress() && address.isSiteLocalAddress()) {
                    if (nic.getName().startsWith("wlan") || nic.getName().startsWith("ap")) return address.getHostAddress();
                    fallback = address.getHostAddress();
                }
        }
        return fallback;
    }
    private void fail(String text) { message = text; main.post(this::requestStop); }
    public void setLocation(boolean enabled) {
        if (enabled && !isStreaming()) throw new IllegalStateException("Start streaming first");
        if (enabled && location.permitted() && Build.VERSION.SDK_INT >= 29)
            startForeground(1, notification(), ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA
                | ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK | ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION);
        location.set(enabled);
    }
    public void requestStop() {
        location.stop();
        generation++;
        streaming = false; starting = false; url = null;
        if (!message.startsWith("Could not") && !message.startsWith("Camera") && !message.startsWith("Capture")) message = "Streaming stopped.";
        worker.post(this::releaseCamera);
        stopForeground(true); stopSelf();
    }
    private void releaseCamera() {
        if (controls != null) { controls.close(); controls = null; }
        torchOn = false; torchAvailable = false;
        if (camera != null) { camera.setPreviewCallbackWithBuffer(null); camera.release(); camera = null; }
        if (server != null) { server.close(); server = null; }
        latest = null;
        if (texture != null) { texture.setOnFrameAvailableListener(null); texture.release(); texture = null; }
        if (display != EGL14.EGL_NO_DISPLAY) {
            EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT);
            if (surface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, surface);
            if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context);
            EGL14.eglTerminate(display); EGL14.eglReleaseThread();
            display = EGL14.EGL_NO_DISPLAY; surface = EGL14.EGL_NO_SURFACE; context = EGL14.EGL_NO_CONTEXT;
        }
        if (wifi != null) { if (wifi.isHeld()) wifi.release(); wifi = null; }
        if (cpu != null) { if (cpu.isHeld()) cpu.release(); cpu = null; }
    }
    @Override public void onDestroy() {
        location.stop();
        generation++;
        streaming = false; starting = false;
        worker.post(() -> { releaseCamera(); thread.quitSafely(); });
        super.onDestroy();
    }
}
