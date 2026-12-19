"""Optional PC inference: python -m phone_camera.vlm --question 'What do you see?'"""
import argparse
import json
from pathlib import Path
import sys
import time
from .reader import PhoneCamera


def main():
    parser = argparse.ArgumentParser(description='Ask the existing local Moondream VLM about the phone camera')
    parser.add_argument('--question', default='Describe what you see.')
    parser.add_argument('--url', help='Optional viewer or stream URL; defaults to project url.txt')
    parser.add_argument('--repeat', action='store_true', help='Take a fresh frame after each answer')
    args = parser.parse_args()
    app = Path(__file__).resolve().parents[1] / 'moondream-live-vqa'
    sys.path.insert(0, str(app))
    from config.settings import build_config, load_env_file
    from src.vlm.moondream_engine import MoondreamEngine
    load_env_file()
    config = build_config()
    engine = MoondreamEngine(config.model, config.inference)
    with PhoneCamera(args.url) as camera:
        camera.read(timeout=8)  # Verify video before loading the model.
        engine.load()
        previous = None
        try:
            while True:
                frame = camera.read(timeout=8, max_age=1.0, after_id=previous)
                previous = frame.frame_id
                answer = engine.ask(args.question, image=frame.to_pil(),
                    frame_id=frame.frame_id, frame_timestamp=frame.timestamp,
                    cache_key=f'phone-{frame.frame_id}-{frame.received_at}')
                print(json.dumps(answer, default=str), flush=True)
                if not args.repeat: break
                time.sleep(.05)
        except KeyboardInterrupt:
            pass
        finally:
            engine.unload()

if __name__ == '__main__': main()
