//! DashScope workspace routing, semantic VAD and audio-before-image ordering.
use serde_json::{Value, json};
use url::Url;

use super::{
    Arc, Brain, ModelError, MotorMode, ProfileConfig, openai_compat,
    transport::{Socket, Transport},
};
use crate::{
    config::{EpochSnapshot, ProviderCacheConfig, ProviderConfig, QwenRegion},
    models::{
        ContinuationTrigger, ImagePrerequisite, InteractiveCapabilities, NegotiatedSession,
        UsageScope,
        exchange::interactive::{
            AudioPolicy, Event, Frames, InteractiveWire, Live, Outbound, negotiate,
        },
        wire::realtime,
    },
};

pub(crate) fn endpoint(provider: &ProviderConfig) -> Option<String> {
    if let Some(endpoint) = &provider.endpoint {
        return Some(endpoint.clone());
    }
    let (region, legacy) = match provider.region.unwrap_or_default() {
        QwenRegion::Beijing => ("cn-beijing", "dashscope.aliyuncs.com"),
        QwenRegion::Singapore => ("ap-southeast-1", "dashscope-intl.aliyuncs.com"),
    };
    if let Some(id) = &provider.workspace_id {
        if id.is_empty() || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
            return None;
        }
        return Some(format!("wss://{id}.{region}.maas.aliyuncs.com"));
    }
    if provider
        .model
        .as_deref()
        .is_some_and(|model| model.starts_with("qwen3.8"))
    {
        return None;
    }
    Some(format!("wss://{legacy}"))
}
pub(in crate::models) fn route(profile: &ProfileConfig) -> Result<Url, ModelError> {
    let mut url = super::transport::parse_endpoint(profile.endpoint_url()?)?;
    if !matches!(url.scheme(), "wss" | "ws") {
        return Err(ModelError::Config(
            "Qwen Realtime requires a WebSocket endpoint".into(),
        ));
    }
    const PATH: &str = "/api-ws/v1/realtime";
    let path = url.path().trim_end_matches('/');
    let prefix = path.strip_suffix(PATH).unwrap_or(path);
    url.set_path(&format!("{prefix}{PATH}"));
    let model = profile
        .model
        .as_deref()
        .unwrap_or("qwen3.8-omni-flash-realtime");
    url.query_pairs_mut().append_pair("model", model);
    Ok(url)
}

pub(super) fn build(
    profile: &ProfileConfig,
    api_key: Option<&str>,
    motor: MotorMode,
) -> Result<Arc<dyn Brain>, ModelError> {
    Ok(Arc::new(DashScopeRealtime::client(
        profile, api_key, motor,
    )?))
}

// DashScope Qwen Omni Realtime requires at least one audio frame in the active
// input_audio_buffer before input_image_buffer.append (20 ms silence at 16 kHz).
const SILENT_PRIMER_SAMPLES: usize = 320;

#[derive(Clone)]
pub(in crate::models) struct DashScopeRealtime {
    cache: ProviderCacheConfig,
    custom: bool,
    audio_before_image: bool,
    audio_buffered: bool,
    calls: realtime::ResponseCalls,
}

impl DashScopeRealtime {
    pub(in crate::models) fn client(
        profile: &ProfileConfig,
        key: Option<&str>,
        motor: MotorMode,
    ) -> Result<Live, ModelError> {
        let url = route(profile)?;
        let host = url.host_str().unwrap_or_default();
        let custom = !host.trim_end_matches('.').ends_with(".aliyuncs.com");
        let wire = Self {
            cache: profile.cache.clone().unwrap_or_default(),
            calls: Default::default(),
            custom,
            audio_before_image: !custom,
            audio_buffered: false,
        };
        Ok(Live::with_wire(
            Transport::realtime(url, key)?,
            wire,
            motor,
            true,
            profile,
        ))
    }
}

impl InteractiveWire for DashScopeRealtime {
    fn setup<'a>(
        &'a mut self,
        socket: &'a mut Socket,
        prefix: &'a EpochSnapshot,
        tools: Option<Vec<Value>>,
        base: Option<&'a str>,
    ) -> crate::models::wire::Setup<'a> {
        Box::pin(async move {
            // Keep the stable reference prefix ahead of the rolling summary.
            // Only compatible gateways accept explicit local KV slot hints.
            let stable = self
                .cache
                .cache_prompt
                .unwrap_or(self.cache.prompt_cache_key.is_some() || self.cache.id_slot.is_some());
            let mut session =
                realtime::instructions(tools.unwrap_or_default(), prefix, stable, base);
            session["input_audio_format"] = json!("pcm16");
            session["output_audio_format"] = json!("pcm16");
            if self.custom {
                openai_compat::cache(&mut session, &self.cache);
            }
            let negotiated = setup_session(socket, session, self.custom).await?;
            self.audio_before_image =
                negotiated.capabilities.image_prerequisite == Some(ImagePrerequisite::AudioSent);
            self.audio_buffered = false;
            Ok(negotiated)
        })
    }

    fn interrupted(&mut self) {
        self.calls = Default::default();
        self.audio_buffered = false;
    }

    fn audio_policy(&self) -> AudioPolicy {
        AudioPolicy::Buffered
    }

    fn encode(&mut self, message: Outbound<'_>) -> Frames {
        match message {
            Outbound::Audio(pcm) => {
                if !pcm.is_empty() {
                    self.audio_buffered = true;
                }
                realtime::encode(Outbound::Audio(pcm))
            }
            Outbound::Image(data) => {
                let image = json!({"type":"input_image_buffer.append","image":data});
                if self.audio_before_image && !self.audio_buffered {
                    let mut frames = realtime::encode(Outbound::Audio(vec![0; SILENT_PRIMER_SAMPLES]));
                    frames.now.push(image);
                    self.audio_buffered = true;
                    frames
                } else {
                    image.into()
                }
            }
            Outbound::Commit | Outbound::Respond => {
                self.audio_buffered = false;
                realtime::encode(message)
            }
            other => realtime::encode(other),
        }
    }

    fn decode(
        &mut self,
        value: Value,
        stale: &dyn Fn(Option<&str>) -> bool,
    ) -> Result<Vec<Event>, ModelError> {
        if matches!(
            value["type"].as_str(),
            Some(
                "input_audio_buffer.committed"
                    | "input_audio_buffer.cleared"
                    | "response.created"
                    | "response.done"
            )
        ) {
            self.audio_buffered = false;
        }
        self.calls.decode(value, stale, true)
    }
}

pub(in crate::models) async fn configure(
    socket: &mut Socket,
    session: Value,
) -> Result<(), ModelError> {
    setup_session(socket, session, false).await.map(|_| ())
}

async fn setup_session(
    socket: &mut Socket,
    mut session: Value,
    custom: bool,
) -> Result<NegotiatedSession, ModelError> {
    let detection =
        json!({"type":"semantic_vad","create_response":false,"interrupt_response":true});
    session["modalities"] = json!(["text", "audio"]);
    session["turn_detection"] = detection.clone();
    let tools = session.get("tools").is_some();
    let ack = realtime::update_session(socket, session).await?;
    if detection
        .as_object()
        .unwrap()
        .iter()
        .any(|(key, expected)| ack["turn_detection"][key] != *expected)
    {
        return Err(ModelError::Protocol(
            "Expected Qwen session.updated with semantic_vad and manual response creation".into(),
        ));
    }
    dashscope_session(&ack, tools, custom)
}

fn dashscope_session(
    ack: &Value,
    tools: bool,
    custom: bool,
) -> Result<NegotiatedSession, ModelError> {
    let mut session = negotiate(
        ack,
        InteractiveCapabilities {
            audio_input: true,
            audio_output: true,
            vision: true,
            tools,
            image_prerequisite: Some(ImagePrerequisite::AudioOrTextSent),
            continuation: Some(ContinuationTrigger::ResponseCreate),
            // Semantic VAD handles interruption at the server.
            usage: UsageScope::Live,
            ..Default::default()
        },
    )?;
    if !custom {
        session.capabilities.image_prerequisite = Some(ImagePrerequisite::AudioSent);
        session.capabilities.cumulative_ack = false;
    }
    Ok(session)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn official_dashscope_never_unlocks_images_with_text() {
        let ack = json!({"id":"q", "capabilities":{"image_prerequisite":"audio_or_text_sent"}});
        let session = dashscope_session(&ack, false, false).unwrap();
        let caps = session.capabilities;
        assert_eq!(session.engine_session.as_deref(), Some("q"));
        assert!(!caps.tools && !caps.image_ready(false, true));
        assert!(caps.image_ready(true, false));
        assert_eq!(caps.image_prerequisite, Some(ImagePrerequisite::AudioSent));
        let text = realtime::encode(Outbound::Text("hello"));
        assert_eq!(text.now.len(), 1);
        assert_eq!(text.now[0]["item"]["content"][0]["type"], "input_text");
        assert_eq!(text.after_screen.unwrap()["type"], "response.create");
    }

    #[test]
    fn compatible_gateways_honor_the_declared_prerequisite() {
        for (rule, without_media, after_text) in [
            ("audio_sent", false, false),
            ("audio_or_text_sent", false, true),
            ("none", true, true),
        ] {
            let ack = json!({"capabilities":{"image_prerequisite":rule, "tools":false}});
            let caps = dashscope_session(&ack, true, true).unwrap().capabilities;
            assert!(!caps.tools);
            assert_eq!(caps.image_ready(false, false), without_media);
            assert_eq!(caps.image_ready(false, true), after_text);
            assert!(caps.image_ready(true, false));
        }
    }

    #[test]
    fn dashscope_primes_silent_audio_before_image_when_audio_buffer_is_empty() {
        let mut wire = DashScopeRealtime {
            cache: Default::default(),
            custom: false,
            audio_before_image: true,
            audio_buffered: false,
            calls: Default::default(),
        };
        // First image after an empty audio buffer prepends a silent PCM16 frame.
        let first = wire.encode(Outbound::Image("img1"));
        assert_eq!(first.now.len(), 2);
        assert_eq!(first.now[0]["type"], "input_audio_buffer.append");
        assert_eq!(
            first.now[1],
            json!({"type":"input_image_buffer.append","image":"img1"})
        );
        // Second image in the same audio buffer cycle sends only the image.
        let second = wire.encode(Outbound::Image("img2"));
        assert_eq!(second.now.len(), 1);
        assert_eq!(second.now[0]["type"], "input_image_buffer.append");

        // Server turn completion resets the audio buffer, requiring a primer again.
        wire.decode(
            json!({"type":"response.done","response":{"id":"r1","status":"completed"}}),
            &|_| false,
        )
        .unwrap();
        let after_done = wire.encode(Outbound::Image("img3"));
        assert_eq!(after_done.now.len(), 2);
        assert_eq!(after_done.now[0]["type"], "input_audio_buffer.append");
        assert_eq!(after_done.now[1]["type"], "input_image_buffer.append");

        // Real microphone audio satisfies the constraint without a silent primer.
        wire.decode(json!({"type":"input_audio_buffer.committed"}), &|_| false)
            .unwrap();
        let real_audio = wire.encode(Outbound::Audio(vec![1, -1]));
        assert_eq!(real_audio.now.len(), 1);
        assert_eq!(real_audio.now[0]["type"], "input_audio_buffer.append");
        let after_real_audio = wire.encode(Outbound::Image("img4"));
        assert_eq!(after_real_audio.now.len(), 1);
        assert_eq!(after_real_audio.now[0]["type"], "input_image_buffer.append");
    }

    #[test]
    fn compatible_gateway_without_audio_prerequisite_sends_image_without_primer() {
        let mut wire = DashScopeRealtime {
            cache: Default::default(),
            custom: true,
            audio_before_image: false,
            audio_buffered: false,
            calls: Default::default(),
        };
        let frames = wire.encode(Outbound::Image("img"));
        assert_eq!(frames.now.len(), 1);
        assert_eq!(
            frames.now[0],
            json!({"type":"input_image_buffer.append","image":"img"})
        );
    }
}
