package org.jerry.phonecamera;

import android.Manifest;
import android.app.Activity;
import android.content.*;
import android.content.pm.PackageManager;
import android.graphics.*;
import android.os.*;
import android.view.*;
import android.widget.*;

public final class MainActivity extends Activity {
    private TextView status, badge;
    private Button toggle, share, gps;
    private EditText publicLink;
    private Spinner cameraChoice, emotionChoice;
    private SeekBar intensity, blush;
    private ImageView preview;
    private FaceView face;
    private ScrollView panel;
    private CheckBox showPreview, mirror;
    private CameraService service;
    private boolean bound;
    private Bitmap shown;
    private byte[] shownBytes;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final ServiceConnection connection = new ServiceConnection() {
        public void onServiceConnected(ComponentName name, IBinder binder) { service = ((CameraService.LocalBinder)binder).service(); face.setService(service); refresh(); }
        public void onServiceDisconnected(ComponentName name) { service = null; face.setService(null); }
    };
    private final Runnable refreshLoop = new Runnable() {
        public void run() { refresh(); ui.postDelayed(this, 200); }
    };
    private int dp(int value) { return (int)(value*getResources().getDisplayMetrics().density+.5f); }
    private TextView label(String text, int size) {
        TextView view = new TextView(this); view.setText(text); view.setTextSize(size); view.setTextColor(Color.rgb(198,234,243)); view.setPadding(0,dp(8),0,dp(4)); return view;
    }
    private Button button(String text, LinearLayout parent) { Button result=new Button(this); result.setText(text); parent.addView(result); return result; }
    private Spinner choices(String[] values, LinearLayout parent) {
        Spinner view=new Spinner(this); ArrayAdapter<String> adapter=new ArrayAdapter<>(this,android.R.layout.simple_spinner_dropdown_item,values); view.setAdapter(adapter); parent.addView(view); return view;
    }
    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        receivePublicLink(getIntent());
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_FULLSCREEN | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY | View.SYSTEM_UI_FLAG_LAYOUT_STABLE | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION);
        FrameLayout root=new FrameLayout(this); root.setBackgroundColor(Color.rgb(4,10,20));
        face=new FaceView(this); root.addView(face,new FrameLayout.LayoutParams(-1,-1)); face.setOnClickListener(v -> showControls(panel.getVisibility()!=View.VISIBLE));
        badge=label("JERRY  ·  Tap face to start",12); badge.setPadding(dp(18),dp(4),dp(18),dp(12));
        FrameLayout.LayoutParams badgeParams=new FrameLayout.LayoutParams(-2,-2,Gravity.BOTTOM|Gravity.LEFT); root.addView(badge,badgeParams);
        Button menu=new Button(this); menu.setText("Controls"); menu.setAlpha(.65f);
        FrameLayout.LayoutParams menuParams=new FrameLayout.LayoutParams(-2,dp(48),Gravity.TOP|Gravity.RIGHT); menuParams.setMargins(0,dp(8),dp(14),0); root.addView(menu,menuParams);
        panel=new ScrollView(this); panel.setFillViewport(true); panel.setBackgroundColor(Color.argb(245,18,32,45));
        LinearLayout controls=new LinearLayout(this); controls.setOrientation(LinearLayout.VERTICAL); controls.setPadding(dp(18),dp(10),dp(18),dp(24)); panel.addView(controls);
        controls.addView(label("JERRY / FACE & CAMERA",19));
        status=label("Ready. Tap Start streaming.",13); status.setTextIsSelectable(true); controls.addView(status);
        LinearLayout row=new LinearLayout(this); controls.addView(row);
        toggle=button("Start streaming",row); share=button("Copy PC link",row); share.setEnabled(false);
        controls.addView(label("Password-protected public camera link",13));
        publicLink=new EditText(this); publicLink.setSingleLine(true);
        publicLink.setTextColor(Color.WHITE); publicLink.setHint("https://your-sharing-address");
        publicLink.setInputType(android.text.InputType.TYPE_CLASS_TEXT|android.text.InputType.TYPE_TEXT_VARIATION_URI);
        publicLink.setText(getSharedPreferences("jerry",MODE_PRIVATE).getString("public_share_url",""));
        controls.addView(publicLink);
        button("Copy public link",controls).setOnClickListener(v -> {
            String link=validPublicLink(publicLink.getText().toString());
            if(link==null) { Toast.makeText(this,"Enter the public HTTPS link from the computer",Toast.LENGTH_LONG).show(); return; }
            getSharedPreferences("jerry",MODE_PRIVATE).edit().putString("public_share_url",link).apply();
            ((android.content.ClipboardManager)getSystemService(CLIPBOARD_SERVICE)).setPrimaryClip(ClipData.newPlainText("Jerry public camera",link));
            Toast.makeText(this,"Public link copied; viewers must enter the sharing password",Toast.LENGTH_LONG).show();
        });
        controls.addView(label("Share the public link with viewers. The computer must stay on and connected to this phone. Update the public link here if the computer creates a new tunnel. Copy PC link is private and connects the phone to Jerry.",12));
        controls.addView(label("Camera (stop streaming to change)",13));
        cameraChoice=choices(new String[]{"Front camera","Rear camera"},controls);
        cameraChoice.setSelection(getSharedPreferences("jerry",MODE_PRIVATE).getString("camera","front").equals("rear") ? 1 : 0);
        cameraChoice.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            public void onNothingSelected(AdapterView<?> parent) {}
            public void onItemSelected(AdapterView<?> parent,View view,int position,long id) {
                getSharedPreferences("jerry",MODE_PRIVATE).edit().putString("camera",position==0 ? "front" : "rear").apply();
            }
        });
        gps=button("Enable GPS",controls);
        showPreview=new CheckBox(this); showPreview.setText("Show camera preview in controls"); controls.addView(showPreview);
        mirror=new CheckBox(this); mirror.setText("Mirror local preview"); controls.addView(mirror); mirror.setChecked(getSharedPreferences("jerry",MODE_PRIVATE).getBoolean("mirror",true));
        mirror.setOnCheckedChangeListener((v,checked) -> { preview.setScaleX(checked ? -1 : 1); getSharedPreferences("jerry",MODE_PRIVATE).edit().putBoolean("mirror",checked).apply(); });
        preview=new ImageView(this); preview.setScaleType(ImageView.ScaleType.FIT_CENTER); preview.setScaleX(mirror.isChecked() ? -1 : 1); controls.addView(preview,new LinearLayout.LayoutParams(-1,dp(150))); preview.setVisibility(View.GONE);
        showPreview.setOnCheckedChangeListener((v,checked) -> { preview.setVisibility(checked ? View.VISIBLE : View.GONE); refresh(); });
        controls.addView(label("Try an expression",15)); emotionChoice=choices(FaceState.EMOTIONS,controls);
        controls.addView(label("Emotion intensity",13)); intensity=new SeekBar(this); intensity.setMax(100); intensity.setProgress(75); controls.addView(intensity);
        controls.addView(label("Blush",13)); blush=new SeekBar(this); blush.setMax(100); controls.addView(blush);
        button("Show expression",controls).setOnClickListener(v -> localExpression());
        LinearLayout gestures=new LinearLayout(this); controls.addView(gestures);
        button("Blink",gestures).setOnClickListener(v -> localCommand("gesture","blink"));
        button("Wink",gestures).setOnClickListener(v -> localCommand("gesture","wink_left"));
        button("Reset",gestures).setOnClickListener(v -> localCommand("reset",true));
        button("Stop speaking",controls).setOnClickListener(v -> { if(service!=null) service.stopSpeaking(); });
        button("Close controls",controls).setOnClickListener(v -> showControls(false));
        controls.addView(label("Keep the phone and computer on the same trusted Wi-Fi. The private link permits camera, speech, expressions and enabled location access. The face stays awake while this app is visible.",12));
        FrameLayout.LayoutParams panelParams=new FrameLayout.LayoutParams(Math.min(dp(390),getResources().getDisplayMetrics().widthPixels),-1,Gravity.RIGHT); root.addView(panel,panelParams); panel.setVisibility(View.GONE);
        root.setOnApplyWindowInsetsListener((view,insets) -> { root.setPadding(insets.getSystemWindowInsetLeft(),insets.getSystemWindowInsetTop(),insets.getSystemWindowInsetRight(),insets.getSystemWindowInsetBottom()); return insets; });
        setContentView(root);
        menu.setOnClickListener(v -> showControls(panel.getVisibility()!=View.VISIBLE));
        toggle.setOnClickListener(v -> { if(service!=null && service.isStreaming()) service.requestStop(); else startRequested(); refresh(); });
        share.setOnClickListener(v -> {
            if(service!=null && service.url()!=null) {
                ((android.content.ClipboardManager)getSystemService(CLIPBOARD_SERVICE)).setPrimaryClip(ClipData.newPlainText("Jerry camera",service.url()));
                Toast.makeText(this,"Video link copied",Toast.LENGTH_SHORT).show();
            }
        });
        gps.setOnClickListener(v -> {
            if(checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION)!=PackageManager.PERMISSION_GRANTED && checkSelfPermission(Manifest.permission.ACCESS_COARSE_LOCATION)!=PackageManager.PERMISSION_GRANTED)
                requestPermissions(new String[]{Manifest.permission.ACCESS_FINE_LOCATION,Manifest.permission.ACCESS_COARSE_LOCATION},3);
            else enableGps();
        });
    }
    private static String validPublicLink(String value) {
        try {
            java.net.URI uri=new java.net.URI(value.trim());
            if(!"https".equalsIgnoreCase(uri.getScheme()) || uri.getHost()==null || uri.getRawUserInfo()!=null || uri.getFragment()!=null) return null;
            return uri.toASCIIString();
        } catch(Exception error) { return null; }
    }
    private void receivePublicLink(Intent intent) {
        String value=intent==null ? null : intent.getStringExtra("public_share_url");
        String checked=value==null ? null : validPublicLink(value);
        if(checked!=null) getSharedPreferences("jerry",MODE_PRIVATE).edit().putString("public_share_url",checked).apply();
    }
    @Override protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent); setIntent(intent); receivePublicLink(intent);
        if(publicLink!=null) publicLink.setText(getSharedPreferences("jerry",MODE_PRIVATE).getString("public_share_url",""));
    }
    private void showControls(boolean show) { panel.setVisibility(show ? View.VISIBLE : View.GONE); refresh(); }
    private void localCommand(String key,Object value) {
        if(service==null) return;
        try { service.faceCommand(new org.json.JSONObject().put(key,value)); }
        catch(Exception e) { Toast.makeText(this,e.getMessage(),Toast.LENGTH_SHORT).show(); }
    }
    private void localExpression() {
        if(service==null) return;
        try {
            service.faceCommand(new org.json.JSONObject().put("emotion",emotionChoice.getSelectedItem().toString())
                .put("intensity",intensity.getProgress()/100.0).put("blush",blush.getProgress()/100.0));
        } catch(Exception e) { Toast.makeText(this,e.getMessage(),Toast.LENGTH_SHORT).show(); }
    }
    private void startRequested() {
        if(checkSelfPermission(Manifest.permission.CAMERA)!=PackageManager.PERMISSION_GRANTED) { requestPermissions(new String[]{Manifest.permission.CAMERA},1); return; }
        try {
            Intent intent=new Intent(this,CameraService.class);
            if(Build.VERSION.SDK_INT>=26) startForegroundService(intent); else startService(intent);
            if(Build.VERSION.SDK_INT>=33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS)!=PackageManager.PERMISSION_GRANTED)
                requestPermissions(new String[]{Manifest.permission.POST_NOTIFICATIONS},2);
        } catch(RuntimeException e) { status.setText("Could not start streaming: "+e.getMessage()); }
    }
    private void enableGps() {
        try {
            if(service==null || !service.isStreaming()) { Toast.makeText(this,"Start streaming first",Toast.LENGTH_LONG).show(); return; }
            service.setLocation(true); Toast.makeText(this,"GPS requested; see dashboard for accuracy",Toast.LENGTH_LONG).show();
        } catch(RuntimeException e) { Toast.makeText(this,"Open Location settings and retry",Toast.LENGTH_LONG).show(); }
    }
    private void refresh() {
        if(service==null) return;
        String text=service.message(); if(!status.getText().toString().equals(text)) status.setText(text);
        boolean active=service.isStreaming();
        toggle.setText(active ? "Stop streaming" : "Start streaming"); share.setEnabled(service.url()!=null); gps.setEnabled(active); cameraChoice.setEnabled(!active);
        String mode=service.faceFrame().speaking ? "Speaking" : active ? "Streaming" : "Tap face to start";
        badge.setText("JERRY  ·  "+mode);
        if(panel.getVisibility()!=View.VISIBLE || !showPreview.isChecked()) return;
        byte[] jpeg=service.frame();
        if(jpeg!=shownBytes) {
            Bitmap next=jpeg==null ? null : BitmapFactory.decodeByteArray(jpeg,0,jpeg.length); preview.setImageBitmap(next);
            if(shown!=null) shown.recycle(); shown=next; shownBytes=jpeg;
        }
    }
    @Override public void onStart() {
        super.onStart(); bound=bindService(new Intent(this,CameraService.class),connection,BIND_AUTO_CREATE); ui.post(refreshLoop); face.invalidate();
    }
    @Override public void onStop() {
        ui.removeCallbacks(refreshLoop); face.setService(null);
        if(bound) { unbindService(connection); bound=false; service=null; } super.onStop();
    }
    @Override public void onDestroy() { preview.setImageDrawable(null); if(shown!=null) shown.recycle(); super.onDestroy(); }
    @Override public void onRequestPermissionsResult(int code,String[] permissions,int[] results) {
        super.onRequestPermissionsResult(code,permissions,results);
        if(code==1) { if(results.length>0 && results[0]==PackageManager.PERMISSION_GRANTED) startRequested(); else status.setText("Allow camera access in Android Settings, then tap Start."); }
        if(code==3) enableGps();
    }
}
