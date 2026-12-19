#pragma once

#include <cmath>

// Each instance owns one sensor's three most recent consecutive valid samples.
class MedianFilter3 {
 public:
  bool update(float value, float& filtered) {
    if (!std::isfinite(value) || value <= 0.0f) {
      count_ = 0;
      next_ = 0;
      return false;
    }
    samples_[next_] = value;
    next_ = (next_ + 1) % 3;
    if (count_ < 3) ++count_;
    if (count_ < 3) return false;

    float a = samples_[0], b = samples_[1], c = samples_[2];
    if (a > b) { float temp = a; a = b; b = temp; }
    if (b > c) { float temp = b; b = c; c = temp; }
    if (a > b) { float temp = a; a = b; b = temp; }
    filtered = b;
    return true;
  }

 private:
  float samples_[3] = {};
  unsigned int count_ = 0;
  unsigned int next_ = 0;
};
