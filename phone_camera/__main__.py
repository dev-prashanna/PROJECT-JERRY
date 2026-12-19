"""python -m phone_camera --seconds 10 --save /tmp/phone-frame.jpg"""
import argparse
import json
import time
import cv2
from .reader import PhoneCamera, DEFAULT_URL_FILE


def main():
    parser = argparse.ArgumentParser(description='Check the Android phone stream from Python')
    parser.add_argument('--url', help='Viewer or stream URL; defaults to url.txt')
    parser.add_argument('--url-file', default=str(DEFAULT_URL_FILE))
    parser.add_argument('--seconds', type=float, default=5, help='Run duration; 0 keeps running until the window is closed or Q is pressed')
    parser.add_argument('--save', help='Save the last decoded frame to this path')
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    try:
        with PhoneCamera(args.url, url_file=args.url_file) as camera:
            frame = camera.read(timeout=8)
            start = time.monotonic()
            first_id = frame.frame_id
            while args.seconds == 0 or time.monotonic() - start < args.seconds:
                frame = camera.read(timeout=5, after_id=frame.frame_id)
                if args.preview:
                    cv2.imshow('Jerry phone camera', frame.bgr)
                    if cv2.waitKey(1) & 255 == ord('q'): break
                    if cv2.getWindowProperty('Jerry phone camera', cv2.WND_PROP_VISIBLE) < 1: break
            elapsed = time.monotonic() - start
            if args.save and not cv2.imwrite(args.save, frame.bgr):
                raise RuntimeError('Could not save snapshot')
            print(json.dumps({'resolution': list(frame.bgr.shape[1::-1]),
                'decoded_fps': round((frame.frame_id-first_id)/max(elapsed,.001),1),
                'rgb_image_mode': frame.to_pil().mode,
                **camera.diagnostics}, indent=2))
    except (TimeoutError, RuntimeError) as error:
        parser.exit(1, f'{error}\nStart the phone app and put its current link in url.txt.\n')
    finally:
        if args.preview: cv2.destroyAllWindows()

if __name__ == '__main__': main()
