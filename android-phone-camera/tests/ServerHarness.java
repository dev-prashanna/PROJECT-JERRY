package org.jerry.phonecamera;
import java.nio.file.*;
public class ServerHarness {
    private static final class Controls implements StreamServer.Controls {
        private boolean torch, location;
        private int audioId, bytes;
        private String audio = "idle";
        public synchronized String status() {
            return "{\"api_version\":1,\"torch_available\":true,\"torch_on\":" + torch
                + ",\"audio_available\":true,\"audio_id\":" + audioId + ",\"audio_state\":\"" + audio
                + "\",\"audio_route\":\"phone_speaker\",\"audio_bytes\":" + bytes
                + ",\"location_permission\":true,\"location_enabled\":" + location
                + ",\"location\":" + (location ? "{\"latitude\":27.7,\"longitude\":85.3,\"accuracy_m\":5,\"age_s\":2,\"provider\":\"gps\",\"mock\":true}" : "null") + "}";
        }
        public synchronized String torch(boolean on) { torch = on; return status(); }
        public synchronized String location(boolean on) { location = on; return status(); }
        public synchronized String play(byte[] wav) {
            if (wav[0] != 'R' || wav[1] != 'I') throw new IllegalArgumentException("Invalid WAV");
            bytes = wav.length; audioId++; audio = "completed"; return status();
        }
        public synchronized String stopAudio() { audioId++; audio = "stopped"; return status(); }
    }
    public static void main(String[] args) throws Exception {
        try (StreamServer server = args.length > 1 ? new StreamServer(0, new Controls()) : new StreamServer(0)) {
            System.out.println(server.port() + " " + server.token); System.out.flush();
            byte[] jpeg = Files.readAllBytes(Paths.get(args[0]));
            server.publish(jpeg);
            while (System.in.read() != -1) server.publish(jpeg);
        }
    }
}
