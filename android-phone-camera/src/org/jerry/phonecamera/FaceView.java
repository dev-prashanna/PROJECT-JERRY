package org.jerry.phonecamera;

import android.content.Context;
import android.graphics.*;
import android.os.SystemClock;
import android.view.View;
import java.util.Random;

/** Procedural anime eyes, mouth and cheeks. No network work on the UI thread. */
public final class FaceView extends View {
    private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Path path = new Path();
    private final Random random = new Random();
    private CameraService service;
    private final FaceState idle = new FaceState();
    private long last, nextBlink = SystemClock.elapsedRealtime() + 2200, blinkAt;
    private boolean doubleBlink;
    private float eyeOpen = 1, smile = .25f, brow, blush, wide = 1, heart, tears, sparkle, opening, mouthWidth = 1, gazeX, gazeY;
    private Shader backdrop;
    public FaceView(Context context) { super(context); setLayerType(View.LAYER_TYPE_HARDWARE, null); setContentDescription("Jerry animated face. Tap for controls."); }
    public void setService(CameraService service) { this.service = service; invalidate(); }
    @Override protected void onSizeChanged(int w, int h, int oldw, int oldh) {
        backdrop = new RadialGradient(w * .5f, h * .48f, Math.max(w,h) * .65f,
            new int[]{Color.rgb(15,35,48), Color.rgb(4,10,20)}, null, Shader.TileMode.CLAMP);
    }
    private float approach(float current, float target, float amount) { return current + (target-current) * amount; }
    private void color(int color) { p.setShader(null); p.setStyle(Paint.Style.FILL); p.setColor(color); }
    private void stroke(int color, float width) { color(color); p.setStyle(Paint.Style.STROKE); p.setStrokeCap(Paint.Cap.ROUND); p.setStrokeJoin(Paint.Join.ROUND); p.setStrokeWidth(width); }
    @Override protected void onDraw(Canvas c) {
        super.onDraw(c);
        long now = SystemClock.elapsedRealtime();
        float dt = last == 0 ? .016f : Math.min(.1f, (now-last)/1000f); last = now;
        FaceState.Frame frame = service == null ? idle.frame(0,false) : service.faceFrame();
        FaceState.Pose pose = frame.pose;
        String emotion = pose.emotion;
        float strength = pose.intensity, targetOpen=1, targetSmile=.2f, targetBrow=0, targetWide=1, targetBlush=pose.blush, targetHeart=0, targetTears=0, targetSparkle=0;
        if (emotion.equals("happy")) { targetOpen=.75f; targetSmile=.85f; }
        if (emotion.equals("excited")) { targetOpen=1.12f; targetSmile=1; targetSparkle=1; targetWide=1.1f; }
        if (emotion.equals("sad") || emotion.equals("crying")) { targetOpen=.68f; targetSmile=-.9f; targetBrow=-.85f; targetTears=emotion.equals("crying") ? 1 : .12f; }
        if (emotion.equals("angry") || emotion.equals("annoyed")) { targetOpen=emotion.equals("angry") ? .68f : .38f; targetBrow=1; targetSmile=-.6f; }
        if (emotion.equals("surprised")) { targetOpen=1.18f; targetSmile=0; targetWide=.7f; }
        if (emotion.equals("confused") || emotion.equals("thinking")) { targetOpen=.8f; targetBrow=-.25f; targetSmile=-.15f; }
        if (emotion.equals("sleepy")) { targetOpen=.3f; targetSmile=.05f; }
        if (emotion.equals("shy")) { targetOpen=.8f; targetSmile=.6f; targetBlush=Math.max(targetBlush,.75f); }
        if (emotion.equals("affectionate")) { targetOpen=.9f; targetSmile=.85f; targetBlush=Math.max(targetBlush,.65f); targetHeart=1; }
        if (frame.mode.equals("thinking") && !frame.speaking) { targetOpen=.8f; targetBrow=-.3f; }
        float blend=1-(float)Math.exp(-dt/ .16f);
        eyeOpen=approach(eyeOpen,1+(targetOpen-1)*strength,blend);
        smile=approach(smile,.2f+(targetSmile-.2f)*strength,blend);
        brow=approach(brow,targetBrow*strength,blend); wide=approach(wide,1+(targetWide-1)*strength,blend);
        blush=approach(blush,targetBlush,blend); heart=approach(heart,targetHeart*strength,blend);
        tears=approach(tears,targetTears*strength,blend); sparkle=approach(sparkle,targetSparkle*strength,blend);
        float tx=pose.gazeX, ty=pose.gazeY;
        if (frame.mode.equals("thinking") || emotion.equals("thinking")) { tx+=.35f; ty-=.25f; }
        long gestureAge=now-frame.gestureAt;
        if (frame.gesture.startsWith("look_") && gestureAge<1300) {
            tx=frame.gesture.equals("look_left") ? -.8f : frame.gesture.equals("look_right") ? .8f : 0;
            ty=frame.gesture.equals("look_up") ? -.7f : 0;
        }
        if (frame.gesture.equals("blush") && gestureAge<1300) blush=approach(blush,1,blend);
        gazeX=approach(gazeX,tx+(float)Math.sin(now*.00063)*.07f,blend);
        gazeY=approach(gazeY,ty+(float)Math.sin(now*.00041)*.035f,blend);
        if (now>=nextBlink) {
            blinkAt=now;
            if (doubleBlink) { doubleBlink=false; nextBlink=now+2600+random.nextInt(3200); }
            else if (random.nextFloat()<.18f) { doubleBlink=true; nextBlink=now+300; }
            else nextBlink=now+2500+random.nextInt(3500);
        }
        float blink=blinkAt>0 && now-blinkAt<180 ? (float)Math.sin((now-blinkAt)/180f*Math.PI) : 0;
        float leftBlink=blink, rightBlink=blink;
        if (gestureAge<260) {
            float forced=(float)Math.sin(gestureAge/260f*Math.PI);
            if (frame.gesture.equals("blink") || frame.gesture.equals("wink_left")) leftBlink=Math.max(leftBlink,forced);
            if (frame.gesture.equals("blink") || frame.gesture.equals("wink_right")) rightBlink=Math.max(rightBlink,forced);
        }
        float wanted=frame.speaking ? frame.opening : emotion.equals("surprised") ? .35f*strength : 0;
        opening=approach(opening,wanted,1-(float)Math.exp(-dt/.025f));
        float targetWidth=frame.viseme.equals("round") ? .55f : frame.viseme.equals("wide") ? 1.45f : frame.viseme.equals("teeth") ? 1.2f : 1;
        mouthWidth=approach(mouthWidth,targetWidth,1-(float)Math.exp(-dt/.035f));
        p.setStyle(Paint.Style.FILL); p.setShader(backdrop); c.drawRect(0,0,getWidth(),getHeight(),p); p.setShader(null);
        c.save(); float scale=Math.min(getWidth()/1000f,getHeight()/600f);
        c.translate(getWidth()/2f,getHeight()/2f); c.scale(scale,scale);
        c.translate(0,(float)Math.sin(now*.0011)*2.5f);
        // A quiet halo keeps the face readable in a dark room.
        color(Color.argb(10,68,210,230)); c.drawOval(-390,-210,390,245,p);
        cheek(c,-285,85,blush); cheek(c,285,85,blush);
        eye(c,-207,-35,eyeOpen*(1-leftBlink),false,emotion,now);
        eye(c,207,-35,eyeOpen*(1-rightBlink),true,emotion,now);
        mouth(c,now,frame.viseme);
        if (tears>.03f) { tear(c,-285,65+(now%1300)/1300f*100,tears); tear(c,285,65+((now+600)%1300)/1300f*100,tears); }
        if (sparkle>.05f) { star(c,-365,-135,17,sparkle,now*.0006f); star(c,350,65,12,sparkle,-now*.0008f); }
        if (emotion.equals("confused") || frame.mode.equals("thinking")) {
            color(Color.argb((int)(180*strength),128,214,234)); p.setTextSize(47); p.setTypeface(Typeface.create("sans-serif-light",Typeface.NORMAL));
            c.drawText(frame.mode.equals("thinking") ? "···" : "?",330,-155,p);
        }
        color(Color.rgb(87,121,139)); p.setTextSize(13);
        c.restore();
        if (isShown() && getWindowVisibility()==VISIBLE) postInvalidateOnAnimation();
    }
    private void cheek(Canvas c,float x,float y,float amount) {
        if (amount<.01f) return;
        color(Color.WHITE); p.setShader(new RadialGradient(x,y,75,new int[]{Color.argb((int)(110*amount),255,111,157),Color.TRANSPARENT},null,Shader.TileMode.CLAMP));
        c.drawOval(x-80,y-30,x+80,y+30,p); p.setShader(null);
        stroke(Color.argb((int)(150*amount),255,149,179),3);
        for(int i=-1;i<=1;i++) c.drawLine(x+i*13-3,y+8,x+i*13+3,y-8,p);
    }
    private void eye(Canvas c,float x,float y,float openness,boolean right,String emotion,long now) {
        c.save(); c.translate(x,y);
        float asymmetric=emotion.equals("confused") ? (right ? .85f : 1.1f) : 1;
        float h=99*Math.max(.015f,openness)*asymmetric;
        float tilt=brow*(right ? -1 : 1)*10;
        c.rotate(tilt);
        if (openness<.18f) {
            stroke(Color.rgb(174,249,255),10); path.reset(); path.moveTo(-108,0);
            path.quadTo(0,smile>.4f ? -65 : 28,108,0); c.drawPath(path,p); c.restore(); return;
        }
        path.reset(); path.moveTo(-115,-h*.35f); path.cubicTo(-66,-h*1.22f,71,-h*1.22f,115,-h*.35f);
        path.cubicTo(110,h*.8f,-80,h*1.06f,-115,-h*.35f); path.close();
        color(Color.rgb(222,250,255)); c.drawPath(path,p);
        c.save(); c.clipPath(path);
        float px=gazeX*34, py=gazeY*24;
        color(Color.WHITE);
        p.setShader(new LinearGradient(0,-h,0,h,new int[]{Color.rgb(15,94,133),Color.rgb(39,213,226),Color.rgb(145,255,232)},null,Shader.TileMode.CLAMP));
        c.drawOval(px-65*wide,py-108,px+65*wide,py+108,p); p.setShader(null);
        color(Color.rgb(6,29,49)); c.drawOval(px-24*wide,py-80,px+24*wide,py+72,p);
        stroke(Color.argb(170,134,255,240),4); c.drawArc(px-53*wide,py-84,px+53*wide,py+89,25,130,false,p);
        if (heart>.2f) { color(Color.argb((int)(255*heart),255,114,165)); heart(c,px,py,35); }
        color(Color.WHITE); c.drawOval(px-44,py-67,px-13,py-29,p); c.drawCircle(px+30,py+30,10,p); c.drawCircle(px+43,py+44,4,p);
        // A soft upper shadow gives the eyes depth.
        color(Color.argb(55,4,24,40)); c.drawRect(-120,-120,120,-h*.52f,p);
        c.restore();
        stroke(Color.rgb(140,237,249),6); c.drawPath(path,p);
        stroke(Color.rgb(195,251,255),10); path.reset(); path.moveTo(-115,-h*.35f); path.cubicTo(-66,-h*1.22f,71,-h*1.22f,115,-h*.35f); c.drawPath(path,p);
        // Outer lashes follow the eye rather than floating above it.
        float outer=right ? 1 : -1;
        c.drawLine(outer*103,-h*.55f,outer*126,-h*.88f,p);
        stroke(Color.rgb(118,202,219),7); path.reset();
        float angle=brow*(right ? -1 : 1)*30;
        path.moveTo(-84,-h-34-angle); path.quadTo(0,-h-57,84,-h-34+angle); c.drawPath(path,p);
        c.restore();
    }
    private void mouth(Canvas c,long now,String shape) {
        c.save(); c.translate(0,153);
        if (opening<.035f || shape.equals("closed")) {
            stroke(Color.rgb(175,241,247),7); path.reset(); path.moveTo(-49,0); path.quadTo(0,smile*48,49,0); c.drawPath(path,p);
        } else {
            float w=(43+opening*20)*mouthWidth, h=9+opening*47;
            color(Color.rgb(9,18,32)); c.drawOval(-w,-h,w,h,p);
            c.save(); path.reset(); path.addOval(-w,-h,w,h,Path.Direction.CW); c.clipPath(path);
            color(Color.rgb(244,135,173)); c.drawOval(-w*.7f,h*.3f,w*.7f,h*1.4f,p);
            if (shape.equals("teeth") || smile>.55f) { color(Color.rgb(229,250,255)); c.drawRoundRect(-w,-h-5,w,-h+13,8,8,p); }
            c.restore(); stroke(Color.rgb(175,241,247),5); c.drawOval(-w,-h,w,h,p);
        }
        c.restore();
    }
    private void heart(Canvas c,float x,float y,float size) {
        Path h=new Path(); h.moveTo(x,y+size); h.cubicTo(x-size*2,y-size*.25f,x-size,y-size*1.4f,x,y-size*.5f);
        h.cubicTo(x+size,y-size*1.4f,x+size*2,y-size*.25f,x,y+size); c.drawPath(h,p);
    }
    private void tear(Canvas c,float x,float y,float alpha) {
        color(Color.argb((int)(alpha*190),100,211,255)); path.reset(); path.moveTo(x,y-19); path.cubicTo(x-28,y+20,x+28,y+20,x,y-19); c.drawPath(path,p);
        color(Color.argb((int)(alpha*220),225,255,255)); c.drawCircle(x-3,y+2,3,p);
    }
    private void star(Canvas c,float x,float y,float size,float alpha,float angle) {
        c.save(); c.translate(x,y); c.rotate(angle*30); color(Color.argb((int)(alpha*230),255,231,151));
        path.reset(); path.moveTo(0,-size); path.lineTo(size*.28f,-size*.28f); path.lineTo(size,0); path.lineTo(size*.28f,size*.28f);
        path.lineTo(0,size); path.lineTo(-size*.28f,size*.28f); path.lineTo(-size,0); path.lineTo(-size*.28f,-size*.28f); path.close(); c.drawPath(path,p); c.restore();
    }
}
