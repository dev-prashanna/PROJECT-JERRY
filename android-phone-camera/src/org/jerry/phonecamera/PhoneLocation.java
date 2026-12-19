package org.jerry.phonecamera;

import android.Manifest;
import android.content.Context;
import android.content.pm.PackageManager;
import android.location.*;
import android.os.*;
import org.json.JSONObject;

/** Location is opt-in; no location is inferred from IP or camera content. */
public final class PhoneLocation implements LocationListener {
    private final Context context;
    private final LocationManager manager;
    private volatile boolean enabled;
    private volatile Location fix;
    private volatile String error = "";
    public PhoneLocation(Context context) {
        this.context = context;
        manager = (LocationManager)context.getSystemService(Context.LOCATION_SERVICE);
    }
    public boolean permitted() {
        return context.checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
            || context.checkSelfPermission(Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED;
    }
    public void set(boolean active) {
        stop();
        if (!active) return;
        if (!permitted()) { error = "Allow location in the phone app"; return; }
        try {
            boolean registered = false;
            for (String provider : new String[]{LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER}) {
                if (provider.equals(LocationManager.GPS_PROVIDER)
                        && context.checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) != PackageManager.PERMISSION_GRANTED) continue;
                if (manager.isProviderEnabled(provider)) {
                    manager.requestLocationUpdates(provider, 1000, 0, this, Looper.getMainLooper());
                    registered = true;
                }
            }
            enabled = registered;
            if (!registered) error = "Turn on Location in Android Settings";
        } catch (RuntimeException failure) { stop(); error = "Unable to start location updates"; }
    }
    public void stop() {
        try { manager.removeUpdates(this); } catch (RuntimeException ignored) {}
        enabled = false; fix = null; error = "";
    }
    public JSONObject status() {
        JSONObject result = new JSONObject();
        try {
            result.put("location_permission", permitted());
            result.put("location_enabled", enabled);
            result.put("location_error", error);
            result.put("location_state", !permitted() ? "permission_required" : !error.isEmpty() ? "unavailable" : !enabled ? "off" : fix == null ? "waiting_for_fix" : "fix");
            Location current = fix;
            if (current == null) result.put("location", JSONObject.NULL);
            else {
                JSONObject value = new JSONObject();
                value.put("latitude", current.getLatitude());
                value.put("longitude", current.getLongitude());
                value.put("accuracy_m", current.hasAccuracy() ? current.getAccuracy() : JSONObject.NULL);
                value.put("timestamp_ms", current.getTime());
                value.put("age_s", Math.max(0, (SystemClock.elapsedRealtimeNanos() - current.getElapsedRealtimeNanos()) / 1e9));
                value.put("provider", current.getProvider());
                value.put("mock", current.isFromMockProvider());
                result.put("location", value);
            }
        } catch (Exception failure) { throw new IllegalStateException(failure); }
        return result;
    }
    @Override public void onLocationChanged(Location location) { if (enabled) fix = new Location(location); }
    @Override public void onProviderEnabled(String provider) {}
    @Override public void onProviderDisabled(String provider) { fix = null; }
    @Override public void onStatusChanged(String provider, int status, Bundle extras) {}
}
