//! Swiftide's own Agent with the four tools beside an app's own (a `#[swiftide::tool]`), on its OpenAI client (Chat
//! Completions, plain and streamed, and the Responses API) and its Ollama client with the tools as a toolbox: a
//! scripted model on 127.0.0.1 calls all five in one turn, and the test reads the tool schemas the model got and the
//! results the agent sent back. The tools call a stub of the API, or the API itself with `DATACIRCLE_LIVE=1`.

mod common;

use std::sync::{Arc, Mutex};

use async_openai::config::OpenAIConfig;
use common::{Answer, Request, serve};
use serde_json::{Value, json};
use swiftide::{
    agents::Agent,
    chat_completion::{ChatMessage, ToolOutput, errors::ToolError},
    integrations::{ollama::Ollama, ollama::config::OllamaConfig, openai::OpenAI},
    traits::AgentContext,
};
use swiftide_datacircle::Datacircle;

/// The calls the scripted model makes in its first turn: an id, a tool, its arguments, as a strict tool call writes
/// them (every property, null where the model needs none).
const SCRIPT: [(&str, &str, &str); 6] = [
    ("c1", "datacircle_list_apis", r#"{"query":"email finder","limit":2}"#),
    ("c2", "datacircle_best_plans", r#"{"slug":"email-finder","limit":2}"#),
    (
        "c3",
        "datacircle_search_plans",
        r#"{"api":null,"query":"bright data","sort":"price","limit":2,"offset":null}"#,
    ),
    ("c4", "datacircle_provider", r#"{"slug":"Bright Data","limit":null}"#),
    ("c5", "datacircle_best_plans", r#"{"slug":"bright-data","limit":null}"#),
    ("c6", "get_weather", r#"{"city":"Paris"}"#),
];

/// What each result must hold, by call id.
const WANT: [(&str, &str); 6] = [
    ("c1", r#""slug":"email-finder""#),
    ("c2", r#""rank":1"#),
    ("c3", r#""provider":"Bright Data""#),
    ("c4", r#"{"about":"Bright Data has plans on"#),
    ("c5", "Bright Data is a provider, not an API"),
    ("c6", "sunny in Paris"),
];

/// An app's own tool, beside the four.
#[swiftide::tool(
    description = "The weather in a city",
    param(name = "city", description = "The city")
)]
async fn get_weather(_context: &dyn AgentContext, city: &str) -> Result<ToolOutput, ToolError> {
    Ok(format!("sunny in {city}").into())
}

/// A request the scripted model got: the tools it was given, and the results it carried, by call id.
#[derive(Clone, Debug, Default)]
struct Seen {
    tools: Vec<Value>,
    results: Vec<(String, String)>,
    stream: bool,
}

fn text_of(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        // Content parts: their texts, joined.
        Value::Array(parts) => parts.iter().filter_map(|part| part["text"].as_str()).collect(),
        other => other.to_string(),
    }
}

async fn scripted_model(seen: Arc<Mutex<Vec<Seen>>>) -> String {
    serve(move |request: Request| {
        let seen = Arc::clone(&seen);
        async move {
            let body = request.json();
            let mut got = Seen { stream: body["stream"] == true, ..Seen::default() };
            got.tools = body["tools"].as_array().cloned().unwrap_or_default();
            let responses = match (request.method.as_str(), request.path()) {
                ("POST", "/v1/chat/completions") => false,
                ("POST", "/v1/responses") => true,
                _ => return Answer::json(404, r#"{"error":{"message":"not scripted"}}"#),
            };
            if responses {
                for item in body["input"].as_array().into_iter().flatten() {
                    if item["type"] == "function_call_output" {
                        got.results.push((item["call_id"].as_str().unwrap_or_default().to_owned(), text_of(&item["output"])));
                    }
                }
            } else {
                for message in body["messages"].as_array().into_iter().flatten() {
                    if message["role"] == "tool" {
                        got.results.push((
                            message["tool_call_id"].as_str().unwrap_or_default().to_owned(),
                            text_of(&message["content"]),
                        ));
                    }
                }
            }
            let first = got.results.is_empty();
            let stream = got.stream;
            seen.lock().unwrap().push(got);
            match (responses, first, stream) {
                (true, true, _) => {
                    let calls: Vec<Value> = SCRIPT
                        .iter()
                        .map(|(id, name, args)| {
                            json!({"type": "function_call", "id": format!("fc_{id}"), "call_id": id, "name": name, "arguments": args, "status": "completed"})
                        })
                        .collect();
                    response(calls)
                }
                (true, false, _) => response(vec![json!({
                    "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "DONE", "annotations": []}],
                })]),
                (false, true, false) => {
                    let calls: Vec<Value> = SCRIPT
                        .iter()
                        .map(|(id, name, args)| json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}}))
                        .collect();
                    completion(json!({"role": "assistant", "content": null, "tool_calls": calls}), "tool_calls")
                }
                (false, false, false) => completion(json!({"role": "assistant", "content": "DONE"}), "stop"),
                (false, true, true) => {
                    let mut chunks = vec![json!({"role": "assistant", "content": null})];
                    for (index, (id, name, args)) in SCRIPT.iter().enumerate() {
                        // Each call's name first, then its arguments in two pieces.
                        let half = args.len() / 2;
                        chunks.push(json!({"tool_calls": [{"index": index, "id": id, "type": "function", "function": {"name": name, "arguments": ""}}]}));
                        chunks.push(json!({"tool_calls": [{"index": index, "function": {"arguments": &args[..half]}}]}));
                        chunks.push(json!({"tool_calls": [{"index": index, "function": {"arguments": &args[half..]}}]}));
                    }
                    streamed(chunks, "tool_calls")
                }
                (false, false, true) => {
                    streamed(vec![json!({"role": "assistant", "content": "DO"}), json!({"content": "NE"})], "stop")
                }
            }
        }
    })
    .await
}

fn completion(message: Value, finish: &str) -> Answer {
    Answer::json(
        200,
        json!({
            "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "scripted",
            "choices": [{"index": 0, "message": message, "finish_reason": finish, "logprobs": null}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })
        .to_string(),
    )
}

fn streamed(deltas: Vec<Value>, finish: &str) -> Answer {
    let chunk = |choices: Value| json!({"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "scripted", "choices": choices});
    let mut body = String::new();
    for delta in deltas {
        body.push_str(&format!(
            "data: {}\n\n",
            chunk(json!([{"index": 0, "delta": delta, "finish_reason": null}]))
        ));
    }
    body.push_str(&format!(
        "data: {}\n\n",
        chunk(json!([{"index": 0, "delta": {}, "finish_reason": finish}]))
    ));
    let mut usage = chunk(json!([]));
    usage["usage"] = json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15});
    body.push_str(&format!("data: {usage}\n\ndata: [DONE]\n\n"));
    Answer {
        status: 200,
        headers: vec![("Content-Type".into(), "text/event-stream".into())],
        body: body.into_bytes(),
        delay: None,
    }
}

/// A Responses API answer with these output items.
fn response(output: Vec<Value>) -> Answer {
    Answer::json(
        200,
        json!({
            "id": "resp_1", "object": "response", "created_at": 1, "model": "scripted", "status": "completed",
            "output": output, "parallel_tool_calls": true, "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                      "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}},
        })
        .to_string(),
    )
}

/// A stub of the API with what the script's calls need.
async fn stub_api() -> String {
    serve(|request: Request| async move {
        match request.path() {
            "/apis" => Answer::json(200, r#"[{"api":"Employee email","slug":"email-finder","plans":3}]"#),
            "/apis/email-finder/best" => Answer::json(200, r#"{"api":"Employee email","plans":[{"provider":"A","rank":1}]}"#),
            "/plans" => Answer::json(200, r#"{"total":1,"plans":[{"provider":"Bright Data","rank":2}]}"#),
            "/providers/bright-data" => Answer::json(
                200,
                r#"{"provider":"Bright Data","apis":[{"api":"Employee email","rank":4,"plans":[{"plan":"A","rank":4}]}]}"#,
            ),
            path => Answer::json(
                404,
                format!(r#"{{"error":"no API has the slug {}"}}"#, path.split('/').nth(2).unwrap_or_default()),
            ),
        }
    })
    .await
}

async fn datacircle() -> Datacircle {
    if std::env::var("DATACIRCLE_LIVE").as_deref() == Ok("1") {
        Datacircle::new()
    } else {
        Datacircle::builder().base_url(stub_api().await).build()
    }
}

fn openai(model: &str, responses: bool) -> OpenAI {
    OpenAI::builder()
        .client(async_openai::Client::with_config(
            OpenAIConfig::new()
                .with_api_base(format!("{model}/v1"))
                .with_api_key("scripted"),
        ))
        .default_prompt_model("scripted")
        .use_responses_api(responses)
        .build()
        .expect("an OpenAI client")
}

/// The tools and results the model saw, and the agent's last answer.
async fn check(agent: &Agent, seen: &[Seen], stream: bool, responses: bool) {
    assert_eq!(seen.len(), 2, "{seen:?}");
    for request in seen {
        assert_eq!(request.stream, stream);
        let mut names: Vec<&str> = request
            .tools
            .iter()
            .map(|tool| {
                tool["function"]["name"]
                    .as_str()
                    .or(tool["name"].as_str())
                    .unwrap_or_default()
            })
            .collect();
        names.sort_unstable();
        assert_eq!(
            names,
            [
                "datacircle_best_plans",
                "datacircle_list_apis",
                "datacircle_provider",
                "datacircle_search_plans",
                "get_weather",
                "stop"
            ],
        );
        for tool in &request.tools {
            let function = if responses { tool } else { &tool["function"] };
            if !function["name"].as_str().unwrap_or_default().starts_with("datacircle_") {
                continue;
            }
            // As swiftide's OpenAI client sends it, strict: every property required, the optional ones nullable.
            assert_eq!(function["strict"], true, "{function}");
            let parameters = &function["parameters"];
            let properties: Vec<&String> = parameters["properties"].as_object().unwrap().keys().collect();
            let mut required: Vec<&str> = parameters["required"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(Value::as_str)
                .collect();
            required.sort_unstable();
            let mut want: Vec<&str> = properties.iter().map(|key| key.as_str()).collect();
            want.sort_unstable();
            assert_eq!(required, want, "{function}");
            assert!(
                function["description"]
                    .as_str()
                    .unwrap()
                    .contains("https://datacircle.dev")
            );
        }
    }
    let results = &seen[1].results;
    assert_eq!(results.len(), SCRIPT.len(), "{results:?}");
    for (id, want) in WANT {
        let (_, result) = results
            .iter()
            .find(|(call, _)| call == id)
            .unwrap_or_else(|| panic!("no result for {id}: {results:?}"));
        println!("{id}: {result:.200}");
        assert!(result.contains(want), "{id} = {result}, want it to hold {want}");
    }
    let history = agent.history().await.expect("its history");
    let last = history.iter().rev().find_map(|message| match message {
        ChatMessage::Assistant(Some(text), _) => Some(text.clone()),
        _ => None,
    });
    assert_eq!(last.as_deref(), Some("DONE"), "{history:?}");
}

fn tools(datacircle: &Datacircle) -> Vec<Box<dyn swiftide::chat_completion::Tool>> {
    let mut tools = datacircle.tools();
    tools.push(get_weather());
    tools
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn agent_on_chat_completions() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let model = scripted_model(Arc::clone(&seen)).await;
    let mut agent = Agent::builder()
        .llm(&openai(&model, false))
        .tools(tools(&datacircle().await))
        .limit(4)
        .build()
        .expect("an agent");
    agent
        .query("Which email finder API is best?")
        .await
        .expect("the agent's run");
    let seen = seen.lock().unwrap().clone();
    check(&agent, &seen, false, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn agent_streamed() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let model = scripted_model(Arc::clone(&seen)).await;
    let mut agent = Agent::builder()
        .llm(&openai(&model, false))
        .tools(tools(&datacircle().await))
        .streaming(true)
        .limit(4)
        .build()
        .expect("an agent");
    agent
        .query("Which email finder API is best?")
        .await
        .expect("the agent's run");
    let seen = seen.lock().unwrap().clone();
    check(&agent, &seen, true, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn agent_on_responses_api() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let model = scripted_model(Arc::clone(&seen)).await;
    let mut agent = Agent::builder()
        .llm(&openai(&model, true))
        .tools(tools(&datacircle().await))
        .limit(4)
        .build()
        .expect("an agent");
    agent
        .query("Which email finder API is best?")
        .await
        .expect("the agent's run");
    let seen = seen.lock().unwrap().clone();
    check(&agent, &seen, false, true).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn agent_on_ollama_with_a_toolbox() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let model = scripted_model(Arc::clone(&seen)).await;
    let mut config = OllamaConfig::default();
    config.with_api_base(&format!("{model}/v1"));
    let ollama = Ollama::builder()
        .client(async_openai::Client::with_config(config))
        .default_prompt_model("scripted")
        .build()
        .expect("an Ollama client");
    let mut agent = Agent::builder()
        .llm(&ollama)
        .tools([get_weather()])
        .add_toolbox(datacircle().await)
        .limit(4)
        .build()
        .expect("an agent");
    agent
        .query("Which email finder API is best?")
        .await
        .expect("the agent's run");
    let seen = seen.lock().unwrap().clone();
    check(&agent, &seen, false, false).await;
}
