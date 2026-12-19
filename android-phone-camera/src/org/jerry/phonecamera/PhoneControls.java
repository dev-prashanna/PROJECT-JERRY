package org.jerry.phonecamera;

import android.content.Context;
import android.media.*;
import android.os.SystemClock;
import org.json.JSONObject;
import java.nio.*;
import java.util.concurrent.atomic.AtomicLong;

/** Receives Jerry's synthesized PCM speech; never runs a second speech model. */
public final class PhoneControls implements StreamServer.Controls {
    public interface Torch {
        boolean available();
        boolean enabled();
        void set(boolean enabled) throws Exception;
    }
    public interface Location {
        JSONObject status();
        void set(boolean enabled) throws Exception;
    }
    private final FaceState face;
    private final String cameraFacing;
    private int sampleRate;
    private final Torch torch;
    private final Location location;
    private final AudioManager manager;
    private AudioTrack track;
    private final AtomicLong sequence = new AtomicLong();
    private String audioState = "idle", audioError = "", route = "unknown";
    private boolean closed;
    private final AudioManager.OnAudioFocusChangeListener focus = change -> {
        if (change < 0) stopAudio();
    };

    public PhoneControls(Context context, Torch torch, Location location, FaceState face, String cameraFacing) {
        this.face = face; this.cameraFacing = cameraFacing;
        this.torch = torch; this.location = location;
        manager = (AudioManager)context.getSystemService(Context.AUDIO_SERVICE);
    }
    @Override public synchronized String status() {
        try {
            JSONObject state = new JSONObject();
            state.put("api_version", 1);
            state.put("face_api_version", 1);
            state.put("camera_facing", cameraFacing);
            state.put("stream_mirrored", false);
            state.put("face", face.status(position(), "playing".equals(audioState)));
            state.put("torch_available", torch.available());
            state.put("torch_on", torch.enabled());
            state.put("audio_available", !closed);
            state.put("audio_id", sequence.get());
            state.put("audio_state", audioState);
            state.put("audio_error", audioError);
            state.put("audio_route", route);
            state.put("media_volume", manager.getStreamVolume(AudioManager.STREAM_MUSIC));
            JSONObject gps = location.status();
            for (java.util.Iterator<String> keys = gps.keys(); keys.hasNext();) {
                String key = keys.next(); state.put(key, gps.get(key));
            }
            return state.toString();
        } catch (Exception e) { throw new IllegalStateException(e); }
    }
    @Override public String torch(boolean enabled) throws Exception {
        if (closed) throw new IllegalStateException("Service stopped");
        torch.set(enabled); return status();
    }
    public String location(boolean enabled) throws Exception {
        if (closed) throw new IllegalStateException("Service stopped");
        location.set(enabled); return status();
    }
    private double position() {
        return track == null || sampleRate <= 0 ? 0 : (track.getPlaybackHeadPosition() & 0xffffffffL) / (double)sampleRate;
    }
    public synchronized FaceState.Frame faceFrame() { return face.frame(position(), "playing".equals(audioState)); }
    @Override public synchronized String face(String json) throws Exception {
        if (closed) throw new IllegalStateException("Service stopped");
        face.command(new JSONObject(json)); return status();
    }
    @Override public synchronized String speech(byte[] packet) throws Exception {
        if (packet.length < 48) throw new IllegalArgumentException("Incomplete speech packet");
        int size = ByteBuffer.wrap(packet).getInt();
        if (size < 2 || size > 1024 * 1024 || packet.length - size - 4 < 44) throw new IllegalArgumentException("Invalid speech metadata length");
        byte[] wav = java.util.Arrays.copyOfRange(packet, size + 4, packet.length);
        int rate = validateWav(wav);
        JSONObject metadata = new JSONObject(new String(packet, 4, size, java.nio.charset.StandardCharsets.UTF_8));
        FaceState.Speech next = new FaceState.Speech(metadata, (wav.length - 44) / (2.0 * rate));
        return play(wav, next);
    }
    @Override public synchronized String play(byte[] wav) throws Exception { return play(wav, null); }
    private static int validateWav(byte[] wav) {
        ByteBuffer b = ByteBuffer.wrap(wav).order(ByteOrder.LITTLE_ENDIAN);
        if (wav.length < 46 || wav.length > 8 * 1024 * 1024 || (wav.length - 44) % 2 != 0
                || b.getInt(0) != 0x46464952 || b.getInt(8) != 0x45564157
                || b.getInt(4) != wav.length - 8 || b.getInt(12) != 0x20746d66 || b.getInt(16) != 16
                || b.getShort(20) != 1 || b.getShort(22) != 1 || b.getShort(34) != 16
                || b.getInt(36) != 0x61746164 || b.getInt(40) != wav.length - 44)
            throw new IllegalArgumentException("Expected mono PCM16 WAV");
        int rate = b.getInt(24);
        if (rate < 8000 || rate > 48000 || b.getInt(28) != rate * 2 || b.getShort(32) != 2
                || (wav.length - 44) / 2 > rate * 120) throw new IllegalArgumentException("Unsupported audio duration or rate");
        return rate;
    }
    private synchronized String play(byte[] wav, FaceState.Speech performance) throws Exception {
        if (closed) throw new IllegalStateException("Service stopped");
        final int rate = validateWav(wav);
        stopAudio();
        final long id = sequence.incrementAndGet();
        audioError = ""; audioState = "starting"; route = "unknown";
        AudioTrack next = null;
        try {
            if (manager.requestAudioFocus(focus, AudioManager.STREAM_MUSIC,
                    AudioManager.AUDIOFOCUS_GAIN_TRANSIENT) != AudioManager.AUDIOFOCUS_REQUEST_GRANTED)
                throw new IllegalStateException("Phone audio focus unavailable");
            int min = AudioTrack.getMinBufferSize(rate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT);
            if (min <= 0) throw new IllegalStateException("Unsupported phone audio format");
            next = new AudioTrack.Builder()
                .setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
                .setAudioFormat(new AudioFormat.Builder().setSampleRate(rate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO).setEncoding(AudioFormat.ENCODING_PCM_16BIT).build())
                .setBufferSizeInBytes(Math.max(min, rate / 5 * 2)).setTransferMode(AudioTrack.MODE_STREAM).build();
            if (next.getState() != AudioTrack.STATE_INITIALIZED) throw new IllegalStateException("Phone speaker unavailable");
            boolean speaker = false;
            for (AudioDeviceInfo device : manager.getDevices(AudioManager.GET_DEVICES_OUTPUTS)) {
                if (device.getType() == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER) {
                    speaker = next.setPreferredDevice(device); break;
                }
            }
            if (!speaker) throw new IllegalStateException("Cannot select built-in phone speaker");
            sampleRate = rate;
            face.begin(performance);
            track = next;
            final AudioTrack active = next;
            Thread playback = new Thread(() -> playPcm(active, wav, rate, id), "jerry-phone-speaker");
            playback.start();
        } catch (Exception failure) {
            if (next != null) next.release();
            face.end();
            track = null; audioState = "failed"; audioError = failure.getMessage();
            manager.abandonAudioFocus(focus);
            throw failure;
        }
        return status();
    }
    private void playPcm(AudioTrack active, byte[] wav, int rate, long id) {
        try {
            synchronized (this) {
                if (sequence.get() != id || track != active) return;
                active.play(); audioState = "playing";
            }
            int offset = 44;
            while (offset < wav.length && sequence.get() == id) {
                int count = active.write(wav, offset, Math.min(4096, wav.length - offset), AudioTrack.WRITE_BLOCKING);
                if (count <= 0) throw new IllegalStateException("Phone audio write failed");
                offset += count;
            }
            long deadline = SystemClock.elapsedRealtime() + (wav.length - 44) * 500L / rate + 5000;
            while (sequence.get() == id && active.getPlaybackHeadPosition() < (wav.length - 44) / 2) {
                if (SystemClock.elapsedRealtime() > deadline) throw new IllegalStateException("Phone playback stalled");
                Thread.sleep(20);
            }
            synchronized (this) {
                if (sequence.get() == id) {
                    AudioDeviceInfo actual = active.getRoutedDevice();
                    route = actual != null && actual.getType() == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER ? "phone_speaker" : "unconfirmed";
                    audioState = "completed"; face.end();
                }
            }
        } catch (Exception failure) {
            synchronized (this) {
                if (sequence.get() == id) { face.end(); audioState = "failed"; audioError = failure.getMessage(); }
            }
        } finally {
            synchronized (this) {
                // stopAudio owns release when it supersedes this player.
                if (track == active) {
                    active.release(); track = null; manager.abandonAudioFocus(focus);
                }
            }
        }
    }
    @Override public synchronized String stopAudio() {
        sequence.incrementAndGet();
        if (track != null) {
            try { track.pause(); track.flush(); } catch (RuntimeException ignored) {}
            track.release(); track = null;
        }
        manager.abandonAudioFocus(focus);
        face.end();
        audioState = "stopped";
        return status();
    }
    public synchronized void close() { closed = true; stopAudio(); }
}
