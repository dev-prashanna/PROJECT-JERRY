package org.jerry.phonecamera;

import android.os.SystemClock;
import org.json.*;
import java.util.*;

/** Thread-safe expression state and immutable speech timeline. Audio is the clock. */
public final class FaceState {
    public static final String[] EMOTIONS = {"neutral","happy","excited","sad","crying","angry","annoyed","surprised","confused","shy","affectionate","sleepy","thinking"};
    private static final Set<String> SHAPES = new HashSet<>(Arrays.asList("rest","closed","teeth","round","wide","open","small"));
    public static final class Pose {
        public final String emotion;
        public final float intensity, blush, gazeX, gazeY;
        Pose(String emotion, float intensity, float blush, float x, float y) {
            this.emotion = emotion; this.intensity = intensity; this.blush = blush; gazeX = x; gazeY = y;
        }
    }
    public static final class Frame {
        public Pose pose;
        public String viseme = "rest", mode, gesture;
        public float opening;
        public boolean speaking;
        public long gestureAt;
        public double position;
    }
    public static final class Speech {
        final String id, timing;
        final Pose pose;
        final double[] starts, ends;
        final String[] shapes;
        final float[] openings;
        final double[] expressionStarts, expressionEnds;
        final Pose[] expressions;
        Speech(JSONObject json, double duration) throws JSONException {
            id = json.getString("utterance_id");
            if (id.length() < 1 || id.length() > 128) throw new IllegalArgumentException("Invalid utterance id");
            timing = json.optString("timing_source", "audio_energy");
            if (!timing.equals("kokoro_durations") && !timing.equals("audio_energy")) throw new IllegalArgumentException("Unknown timing source");
            pose = parsePose(json.optJSONObject("expression"), neutral());
            JSONArray cues = json.getJSONArray("cues");
            if (cues.length() > 6000) throw new IllegalArgumentException("Too many mouth cues");
            starts = new double[cues.length()]; ends = new double[cues.length()];
            shapes = new String[cues.length()]; openings = new float[cues.length()];
            double previous = 0;
            for (int i = 0; i < cues.length(); i++) {
                JSONObject cue = cues.getJSONObject(i);
                starts[i] = number(cue, "start", 0, 0, duration + .001);
                ends[i] = number(cue, "end", 0, starts[i] + .00001, duration + .001);
                if (starts[i] + .00001 < previous) throw new IllegalArgumentException("Overlapping mouth cues");
                previous = ends[i];
                shapes[i] = cue.getString("viseme");
                if (!SHAPES.contains(shapes[i])) throw new IllegalArgumentException("Unknown mouth shape");
                openings[i] = (float)number(cue, "open", 0, 0, 1);
            }
            JSONArray changes = json.optJSONArray("expressions");
            int count = changes == null ? 0 : changes.length();
            if (count > 128) throw new IllegalArgumentException("Too many expression segments");
            expressionStarts = new double[count]; expressionEnds = new double[count]; expressions = new Pose[count];
            previous = 0;
            for (int i = 0; i < count; i++) {
                JSONObject change = changes.getJSONObject(i);
                expressionStarts[i] = number(change, "start", 0, 0, duration);
                expressionEnds[i] = number(change, "end", duration, expressionStarts[i] + .00001, duration + .001);
                if (expressionStarts[i] + .00001 < previous) throw new IllegalArgumentException("Overlapping expression segments");
                previous = expressionEnds[i]; expressions[i] = parsePose(change, pose);
            }
        }
    }
    private Pose manual = neutral();
    private Speech speech;
    private boolean override;
    private long expires, gestureAt;
    private String gesture = "", mode = "idle";
    private static Pose neutral() { return new Pose("neutral", .4f, 0, 0, 0); }
    static double number(JSONObject json, String name, double fallback, double low, double high) throws JSONException {
        double value = json.has(name) ? json.getDouble(name) : fallback;
        if (Double.isNaN(value) || Double.isInfinite(value) || value < low || value > high) throw new IllegalArgumentException("Invalid " + name);
        return value;
    }
    private static Pose parsePose(JSONObject json, Pose fallback) throws JSONException {
        if (json == null) return fallback;
        String emotion = json.optString("emotion", fallback.emotion);
        if (!Arrays.asList(EMOTIONS).contains(emotion)) throw new IllegalArgumentException("Unknown emotion");
        return new Pose(emotion, (float)number(json,"intensity",fallback.intensity,0,1),
            (float)number(json,"blush",fallback.blush,0,1), (float)number(json,"gaze_x",fallback.gazeX,-1,1),
            (float)number(json,"gaze_y",fallback.gazeY,-1,1));
    }
    public synchronized void command(JSONObject json) throws JSONException {
        if (json.optBoolean("reset", false)) { manual = neutral(); expires = 0; override = true; gesture = ""; mode = "idle"; return; }
        // A delayed conversational reaction must not override a reply already playing.
        if (json.optBoolean("if_idle", false) && speech != null) return;
        Pose next = parsePose(json, manual);
        double duration = number(json,"duration_s",0,0,300);
        String nextMode = json.optString("mode", mode);
        if (!Arrays.asList("idle","listening","thinking").contains(nextMode)) throw new IllegalArgumentException("Unknown face mode");
        String nextGesture = json.optString("gesture", "");
        if (!nextGesture.isEmpty() && !Arrays.asList("blink","wink_left","wink_right","blush","look_left","look_right","look_up","look_center").contains(nextGesture))
            throw new IllegalArgumentException("Unknown gesture");
        // Mode and gesture updates do not erase an explicit expression override.
        if (json.has("emotion") || json.has("intensity") || json.has("blush") || json.has("gaze_x") || json.has("gaze_y")) {
            manual = next; expires = duration > 0 ? SystemClock.elapsedRealtime() + (long)(duration * 1000) : 0; override = true;
        }
        mode = nextMode;
        if (!nextGesture.isEmpty()) { gesture = nextGesture; gestureAt = SystemClock.elapsedRealtime(); }
    }
    public synchronized void begin(Speech next) { speech = next; override = false; }
    public synchronized void end() {
        if (speech != null && !override) {
            manual = speech.expressions.length > 0
                ? speech.expressions[speech.expressions.length - 1] : speech.pose;
            expires = SystemClock.elapsedRealtime() + 5000;
        }
        speech = null; mode = "idle";
    }
    public synchronized Frame frame(double position, boolean playing) {
        long now = SystemClock.elapsedRealtime();
        if (expires > 0 && now >= expires) { manual = neutral(); expires = 0; override = false; }
        Frame result = new Frame(); result.pose = manual; result.mode = mode;
        result.speaking = playing; result.position = position;
        result.gesture = now - gestureAt < 1500 ? gesture : ""; result.gestureAt = gestureAt;
        if (speech != null && playing) {
            if (!override) {
                result.pose = speech.pose;
                for (int i = 0; i < speech.expressions.length; i++)
                    if (position >= speech.expressionStarts[i] && position < speech.expressionEnds[i]) { result.pose = speech.expressions[i]; break; }
            }
            int index = Arrays.binarySearch(speech.starts, position);
            if (index < 0) index = -index - 2;
            if (index >= 0 && position < speech.ends[index]) { result.viseme = speech.shapes[index]; result.opening = speech.openings[index]; }
        }
        return result;
    }
    public synchronized JSONObject status(double position, boolean playing) throws JSONException {
        Frame frame = frame(position, playing);
        JSONObject json = new JSONObject();
        json.put("emotion", frame.pose.emotion); json.put("intensity", frame.pose.intensity); json.put("blush", frame.pose.blush);
        json.put("gaze_x", frame.pose.gazeX); json.put("gaze_y", frame.pose.gazeY);
        json.put("mode", playing ? "speaking" : mode); json.put("viseme", frame.viseme); json.put("mouth_open", frame.opening);
        json.put("playback_s", position); json.put("utterance_id", speech == null ? JSONObject.NULL : speech.id);
        json.put("timing_source", speech == null ? JSONObject.NULL : speech.timing);
        return json;
    }
}
