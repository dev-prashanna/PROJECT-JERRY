# Phone face connected to the conversation

Launch `./run_phone_jerry.sh` from the workspace root. The dashboard's **Phone &
face** panel uses the existing phone connection in `url.txt`. Select **Phone
speaker** and enable **Speak replies** and **LLM expressions**. Type in Conversation
or use the existing microphone controls. The phone app must be streaming.

The main response model, including the default Codex backend, chooses emotion,
intensity and blush in the same request that produces its spoken answer. This
reuses the configured provider/model and requires no separate MCP server,
sentiment model or extra emotion LLM call.
Control metadata is decoded before chat display, conversation memory, and Kokoro
synthesis. It is buffered safely when streamed across token boundaries. Missing
or invalid metadata falls back to the existing phrase/emoji expression rules.
Complete replies and sentence-streamed/full-duplex replies use the same phone
speaker player, including existing Stop/barge-in cancellation.

Incoming text and completed microphone transcripts also trigger an immediate,
local facial reaction while the reply is being prepared. Local cues cover all 13
supported faces, and ordinary statements return to neutral. Questions generally
use thinking. This adds no model call on the input path. The input expression
stays visible until the reply's expression takes over during phone speech, then
the reply expression holds briefly after playback. Reactions are sent on the face
worker, so a slow phone connection does not block routing or speech generation.
The **LLM expressions** checkbox also controls these automatic reactions.

The Phone & face panel reports active camera, audio state/route, volume, current
expression/mode and the last reply's expression source and lip-sync timing method.
It offers expression/intensity/blush controls, blink, wink and reset. The next
spoken reply applies its own expression. **Test LLM reply** submits an ordinary
conversation request through the dashboard scheduler and enables speech and LLM
expressions. Face controls require phone app 1.4; older app versions keep their
existing speaker/GPS/torch controls. The latest Android build rejects delayed
input reactions after reply speech starts; the host also preserves the reply
expression briefly on currently installed app versions.

`TTS_PHONE_FACE_EMOTIONS` defaults to true and sets the initial LLM-expressions
choice. Turning the dashboard checkbox off disables incoming reactions and uses
local text/emoji rules for spoken replies. Delivery settings never change the spoken answer's factual evidence or
authorize robot motion. Facial emotion does not guarantee emotional vocal acting.

Speech/audio uploads use a bounded 15-second minimum network timeout so camera
encoding and speaker preparation do not hit the shorter status-check deadline.
Playback completion still requires phone-confirmed built-in-speaker routing;
accepting an upload is not reported as completed speech.

## Validation on 2026-12-13

- 110 automated tests passed across reply delivery, Qt phone controls, TTS,
  orchestrator and end-to-end conversation paths. This includes every-character
  directive splitting, invalid metadata, bounded parsing, transcript/memory
  cleanup, full/streamed main-model expression delivery and text-rule fallback.
- Following the final client timeout adjustment, all 24 affected face/control
  tests and six Java/Python HTTP integration tests passed.
- The actual Qt dashboard was launched with the configured Groq
  `openai/gpt-oss-120b` main model, local Kokoro, front-camera input, vision/depth
  services, and physical phone app 1.4. Its **Test LLM reply** action produced
  “Hey there! Great to see you!” with a model-selected happy expression,
  intensity 0.8 and blush 0.2. Kokoro duration cues reached the existing player,
  which confirmed one completed phone-speaker chunk and no playback error.
- Runtime reports and screenshots are saved locally under the ignored directory
  `outputs/dashboard_face_validation/`. These checks establish functional
  delivery and completion, not a measurement of perceived audiovisual accuracy.

See [phone face API and MCP setup](../../phone_camera/FACE.md) for external LLM
clients. Dashboard replies use the internal conversation pipeline; use one speech
controller at a time to avoid superseding an active utterance.
