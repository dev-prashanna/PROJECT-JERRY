#pragma once
#include <cmath>
#include <stdint.h>

struct Vector3 {
  float x=0, y=0, z=0;
  Vector3() = default;
  Vector3(float a,float b,float c):x(a),y(b),z(c){}
  Vector3 operator+(const Vector3& b)const{return {x+b.x,y+b.y,z+b.z};}
  Vector3 operator-(const Vector3& b)const{return {x-b.x,y-b.y,z-b.z};}
  Vector3 operator*(float s)const{return {x*s,y*s,z*s};}
  float norm()const{return std::sqrt(x*x+y*y+z*z);}
};
struct Quaternion {
  float w=1,x=0,y=0,z=0;
  Quaternion()=default;
  Quaternion(float a,float b,float c,float d):w(a),x(b),y(c),z(d){}
  Quaternion conjugate()const{return {w,-x,-y,-z};}
  Quaternion operator*(const Quaternion& b)const{
    return {w*b.w-x*b.x-y*b.y-z*b.z,w*b.x+x*b.w+y*b.z-z*b.y,
      w*b.y-x*b.z+y*b.w+z*b.x,w*b.z+x*b.y-y*b.x+z*b.w};
  }
  void normalize(){float n=std::sqrt(w*w+x*x+y*y+z*z);if(n>0){w/=n;x/=n;y/=n;z/=n;}}
  Vector3 rotate(const Vector3& v)const{Quaternion p=(*this)*Quaternion(0,v.x,v.y,v.z)*conjugate();return {p.x,p.y,p.z};}
  static Quaternion fromGravity(const Vector3& a){
    float roll=std::atan2(a.y,a.z), pitch=std::atan2(-a.x,std::sqrt(a.y*a.y+a.z*a.z));
    float cr=std::cos(roll/2),sr=std::sin(roll/2),cp=std::cos(pitch/2),sp=std::sin(pitch/2);
    return {cr*cp,sr*cp,cr*sp,-sr*sp};
  }
};

// Relative attitude, not a position tracker. Yaw is unobservable without a heading sensor.
class RelativeImu {
 public:
  static const unsigned int CALIBRATION_SAMPLES=150;
  bool calibrated=false, calibrating=false;
  const char* calibrationState="not_calibrated";
  Vector3 gyroBias, relativeDegrees, linearOrigin;
  unsigned int progress=0;
  uint32_t originId=0;

  void beginCalibration(){
    calibrating=true;progress=0;sumA_={};sumG_={};sumA2_={};sumG2_={};
    calibrationState="keep_still";
  }
  void failCalibration(const char* why){calibrating=false;calibrationState=why;}
  void invalidate(){calibrated=false;calibrating=false;calibrationState="tracking_lost_recalibrate";}
  void update(const Vector3& acceleration,const Vector3& gyro,float dt,bool motorsStopped){
    // A calibration must use continuous samples too, including the first boot.
    if(!std::isfinite(dt)||dt<=0||dt>.2f){invalidate();return;}
    if(calibrating){
      if(!motorsStopped){failCalibration("motors_must_be_disarmed");return;}
      sumA_=sumA_+acceleration;sumG_=sumG_+gyro;
      sumA2_=sumA2_+square(acceleration);sumG2_=sumG2_+square(gyro);
      if(++progress>=CALIBRATION_SAMPLES){
        float scale=1.0f/progress;
        Vector3 a=sumA_*scale,g=sumG_*scale;
        Vector3 av=sumA2_*scale-square(a),gv=sumG2_*scale-square(g);
        if(a.norm()<8.5f||a.norm()>11.0f||g.norm()>.08f||maxComponent(av)>.04f||maxComponent(gv)>.0004f){
          failCalibration("motion_detected_try_again");return;
        }
        gyroBias=g;gravityOrigin_=a;q_=Quaternion::fromGravity(a);reference_=q_;
        calibrated=true;calibrating=false;calibrationState="calibrated";originId++;
        relativeDegrees={};linearOrigin={};return;
      }
    }
    if(!calibrated)return;
    Vector3 rate=gyro-gyroBias;
    float length=acceleration.norm();
    // Gentle gravity correction constrains roll/pitch; it cannot correct yaw drift.
    if(length>8.8f&&length<10.8f){
      Vector3 a=acceleration*(1/length);
      Vector3 v=q_.conjugate().rotate({0,0,1});
      Vector3 error={a.y*v.z-a.z*v.y,a.z*v.x-a.x*v.z,a.x*v.y-a.y*v.x};
      rate=rate+error*1.0f;
    }
    Quaternion derivative=q_*Quaternion(0,rate.x,rate.y,rate.z);
    q_.w+=derivative.w*dt*.5f;q_.x+=derivative.x*dt*.5f;
    q_.y+=derivative.y*dt*.5f;q_.z+=derivative.z*dt*.5f;q_.normalize();
    Quaternion relative=reference_.conjugate()*q_;relative.normalize();
    constexpr float degrees=57.295779513f;
    float pitch=2*(relative.w*relative.y-relative.z*relative.x);
    if(pitch>1)pitch=1;if(pitch< -1)pitch=-1;
    relativeDegrees={degrees*std::atan2(2*(relative.w*relative.x+relative.y*relative.z),1-2*(relative.x*relative.x+relative.y*relative.y)),
      degrees*std::asin(pitch),degrees*std::atan2(2*(relative.w*relative.z+relative.x*relative.y),1-2*(relative.y*relative.y+relative.z*relative.z))};
    linearOrigin=relative.rotate(acceleration)-gravityOrigin_;
  }
 private:
  Quaternion q_,reference_;
  Vector3 gravityOrigin_,sumA_,sumG_,sumA2_,sumG2_;
  static Vector3 square(const Vector3& v){return {v.x*v.x,v.y*v.y,v.z*v.z};}
  static float maxComponent(const Vector3& v){return std::fmax(v.x,std::fmax(v.y,v.z));}
};
