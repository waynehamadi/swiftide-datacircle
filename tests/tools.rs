//! The four tools as Swiftide takes them: their specs as its LLM clients read them, and each one called through the
//! Tool trait's own `invoke` with a ToolCall's arguments as a model wrote them, as an agent calls it. On a stub of the
//! API on 127.0.0.1: its answers, its failures (404, 400, 429, 502, HTML, down, a timeout) and the words the model gets
//! of each. `DATACIRCLE_LIVE=1` calls the API itself too.

mod common;

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use common::{Answer, Request, closed_address, serve};
use serde_json::{Value, json};
use swiftide::{
    chat_completion::{Tool, ToolBox, ToolCall, ToolOutput},
    traits::AgentContext,
};
use swiftide_datacircle::{BestPlansArgs, Datacircle, NAMES, ProviderArgs};

async fn stub(paths: Arc<Mutex<Vec<String>>>) -> String {
    let tries = Arc::new(AtomicUsize::new(0));
    serve(move |request: Request| {
        let (paths, tries) = (Arc::clone(&paths), Arc::clone(&tries));
        async move {
            paths.lock().unwrap().push(request.target.clone());
            let api = request.query("api").unwrap_or_default();
            let query = request.query("query").unwrap_or_default();
            match request.path() {
                "/apis" => Answer::json(
                    200,
                    r#"[{"api":"Employee profile","slug":"linkedin-profile","plans":4,"sheetPage":"s","best":null},{"api":"Employee email","slug":"email-finder","plans":3,"providers":2,"best":{"provider":"A","plan":"P","score":70.5,"perThousand":1.5}}]"#,
                ),
                "/apis/email-finder/best" => Answer::json(
                    200,
                    r#"{"api":"Employee email","slug":"email-finder","sheetPage":"s","bestPage":null,"total":3,"plans":[{"provider":"A","rank":1,"score":70.5,"perThousand":1.5,"terms":"long","website":null}]}"#,
                ),
                "/plans" if api == "Bright Data" => Answer::json(400, r#"{"error":"api must be one of: Employee email"}"#),
                "/plans" if query.contains('-') => Answer::json(200, r#"{"total":0,"offset":0,"plans":[]}"#),
                "/plans" => Answer::json(
                    200,
                    r#"{"total":1,"offset":0,"plans":[{"provider":"Bright Data","rank":2,"pay":49.99,"page":"p"}]}"#,
                ),
                "/providers/bright-data" => Answer::json(
                    200,
                    r#"{"provider":"Bright Data","slug":"bright-data","website":null,"apis":[{"api":"Employee profile","slug":"linkedin-profile","rank":null,"plans":[{"plan":"C"}]},{"api":"Employee email","slug":"email-finder","rank":4,"plans":[{"plan":"B","rank":9},{"plan":"A","rank":4,"score":60}]}]}"#,
                ),
                "/providers/down" => Answer::status(502),
                "/providers/html" => Answer::status(200).header("Content-Type", "text/html"),
                "/providers/slow" => Answer::json(200, "{}").after(Duration::from_secs(5)),
                "/providers/busy" => {
                    if tries.fetch_add(1, Ordering::SeqCst) % 2 == 0 {
                        Answer::json(429, r#"{"error":"too many calls"}"#).header("Retry-After", "1")
                    } else {
                        Answer::json(200, r#"{"provider":"Busy","apis":[]}"#)
                    }
                }
                "/providers/full" => Answer::json(429, r#"{"error":"60 calls a minute at most"}"#).header("Retry-After", "1"),
                path if path.starts_with("/apis/") => Answer::json(404, r#"{"error":"no API has the slug nope"}"#),
                _ => Answer::json(404, r#"{"error":"no provider has the slug nope"}"#),
            }
        }
    })
    .await
}

fn datacircle(base: &str) -> Datacircle {
    Datacircle::builder()
        .base_url(base)
        .timeout(Duration::from_secs(2))
        .build()
}

/// A tool call as an agent hands it to the tool: its id, its name, the arguments the model wrote (None for none).
fn tool_call(name: &str, args: Option<&str>) -> ToolCall {
    let mut call = ToolCall::builder();
    call.id("call_1").name(name);
    if let Some(args) = args {
        call.args(args);
    }
    call.build().expect("a tool call")
}

/// The tool `name`'s answer through Tool::invoke, as an agent calls it: its text, or the words of its error, which the
/// agent gives the model.
async fn invoke(datacircle: &Datacircle, name: &str, args: Option<&str>) -> Result<String, String> {
    let tool = datacircle.tool(name).unwrap_or_else(|| panic!("a tool named {name}"));
    let context: &dyn AgentContext = &();
    match tool.invoke(context, &tool_call(name, args)).await {
        Ok(ToolOutput::Text(text)) => Ok(text),
        Ok(other) => panic!("{name}: a text output, not {other:?}"),
        Err(error) => Err(error.to_string()),
    }
}

/// A call's answer as JSON.
async fn call(datacircle: &Datacircle, name: &str, args: &str) -> Value {
    let text = invoke(datacircle, name, Some(args))
        .await
        .unwrap_or_else(|words| panic!("{name} {args}: {words}"));
    serde_json::from_str(&text).unwrap_or_else(|_| panic!("{name}: its text is JSON: {text}"))
}

/// The words of a call that gave no data.
async fn failure(datacircle: &Datacircle, name: &str, args: &str) -> String {
    match invoke(datacircle, name, Some(args)).await {
        Err(words) => words,
        Ok(text) => panic!("{name} {args}: a failure, not {text}"),
    }
}

#[tokio::test]
async fn specs() {
    let datacircle = Datacircle::new();
    let tools = datacircle.tools();
    assert_eq!(tools.len(), 4);
    for (tool, name) in tools.iter().zip(NAMES) {
        assert_eq!(tool.name(), name);
        let spec = tool.tool_spec();
        assert_eq!(spec.name, name);
        assert!(spec.description.contains("https://datacircle.dev"), "{name}");
        let schema = serde_json::to_value(spec.parameters_schema.as_ref().expect("a schema")).unwrap();
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["additionalProperties"], false);
        for (key, field) in schema["properties"].as_object().unwrap() {
            // Strict tool calls (OpenAI's, which swiftide asks for) require every property: the optional ones are
            // nullable, in the one form every client takes, and carry no keyword strict schemas refuse.
            let required = schema["required"].as_array().unwrap().iter().any(|r| r == key);
            assert_eq!(
                field["anyOf"]
                    .as_array()
                    .is_some_and(|kinds| kinds.contains(&json!({"type": "null"}))),
                !required,
                "{name}.{key}"
            );
            for refused in ["default", "minimum", "maximum", "oneOf"] {
                assert!(
                    !field.to_string().contains(&format!("\"{refused}\"")),
                    "{name}.{key}: {refused}"
                );
            }
            assert!(field["description"].is_string(), "{name}.{key}");
        }
    }
    let required = |i: usize| serde_json::to_value(tools[i].tool_spec().parameters_schema).unwrap()["required"].clone();
    assert_eq!(required(0), json!([]));
    assert_eq!(required(1), json!(["slug"]));
    assert_eq!(required(2), json!([]));
    assert_eq!(required(3), json!(["slug"]));
    assert!(datacircle.tool("get_weather").is_none());
    assert_eq!(
        datacircle.tool("datacircle_provider").unwrap().name(),
        "datacircle_provider"
    );
    // As a toolbox, for add_toolbox.
    let boxed = datacircle.available_tools().await.unwrap();
    assert_eq!(
        boxed.iter().map(|tool| tool.name().into_owned()).collect::<Vec<_>>(),
        NAMES
    );
    assert_eq!(ToolBox::name(&datacircle), "Datacircle");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn calls() {
    let paths = Arc::new(Mutex::new(Vec::new()));
    let base = stub(Arc::clone(&paths)).await;
    let datacircle = datacircle(&base);
    let seen = |target: &str| paths.lock().unwrap().iter().any(|path| path == target);

    let apis = call(
        &datacircle,
        "datacircle_list_apis",
        r#"{"query": "email", "limit": null}"#,
    )
    .await;
    assert_eq!(apis["total"], 1);
    assert_eq!(apis["apis"][0]["slug"], "email-finder");
    // No arguments at all, or every one null, as strict tool calls send them.
    for args in [None, Some(""), Some("{}"), Some(r#"{"query": null, "limit": null}"#)] {
        let all: Value =
            serde_json::from_str(&invoke(&datacircle, "datacircle_list_apis", args).await.unwrap()).unwrap();
        assert_eq!(all["total"], 2, "{args:?}");
        assert!(all["apis"][0].get("best").is_none(), "a best of null left out");
    }
    let none = call(&datacircle, "datacircle_list_apis", r#"{"query": "Bright Data"}"#).await;
    assert!(none["note"].as_str().unwrap().contains("datacircle_search_plans"));

    let best = call(
        &datacircle,
        "datacircle_best_plans",
        r#"{"slug": "Email Finder", "limit": "2"}"#,
    )
    .await;
    assert_eq!(best["plans"][0]["provider"], "A");
    assert!(
        best["plans"][0].get("terms").is_none(),
        "only the keys that choose a plan"
    );
    assert!(seen("/apis/email-finder/best?limit=2"));

    let named = call(
        &datacircle,
        "datacircle_search_plans",
        r#"{"api": "Bright Data", "query": null}"#,
    )
    .await;
    assert!(named["note"].as_str().unwrap().contains("No API is named"));
    let priced = call(
        &datacircle,
        "datacircle_search_plans",
        r#"{"api": "Email-finder", "query": null, "sort": "price", "limit": null, "offset": null}"#,
    )
    .await;
    assert_eq!(priced["total"], 1);
    assert!(seen("/plans?api=Email-finder&sort=price"));
    let slug = call(
        &datacircle,
        "datacircle_search_plans",
        r#"{"query": "bright-data", "limit": 3}"#,
    )
    .await;
    assert_eq!(slug["plans"][0]["provider"], "Bright Data");
    assert!(
        slug["note"]
            .as_str()
            .unwrap()
            .contains(r#"whose name holds "bright data""#)
    );
    assert!(seen("/plans?query=bright+data&limit=3"));
    assert_eq!(
        failure(
            &datacircle,
            "datacircle_search_plans",
            r#"{"api": "Bright Data", "query": "growth"}"#
        )
        .await,
        r#"No API is named "Bright Data". datacircle_list_apis gives every API's name and slug."#
    );

    let provider = call(
        &datacircle,
        "datacircle_provider",
        r#"{"slug": "Bright Data", "limit": null}"#,
    )
    .await;
    assert_eq!(provider["apis"][0]["api"], "Employee email", "its best rank first");
    assert_eq!(provider["apis"][0]["best"]["plan"], "A");
    assert_eq!(provider["ranked"], 1);
    assert!(
        provider["about"]
            .as_str()
            .unwrap()
            .starts_with("Bright Data has plans on 2 APIs")
    );

    // A JSON string for arguments, as small models send: the tool's main argument.
    assert_eq!(
        call(&datacircle, "datacircle_best_plans", r#""email-finder""#).await["slug"],
        "email-finder"
    );
    assert_eq!(
        call(&datacircle, "datacircle_provider", r#""Bright Data""#).await,
        provider
    );
    let words = call(&datacircle, "datacircle_search_plans", r#""bright data""#).await;
    assert_eq!(words["plans"][0]["provider"], "Bright Data");

    // Through the boxed tools an agent holds, and the typed calls: the same.
    let tools = datacircle.tools();
    let context: &dyn AgentContext = &();
    let boxed = tools[1]
        .invoke(
            context,
            &tool_call("datacircle_best_plans", Some(r#"{"slug":"email-finder","limit":2}"#)),
        )
        .await
        .unwrap();
    assert!(boxed.content().unwrap().contains(r#""provider":"A""#), "{boxed}");
    let typed = datacircle
        .provider(ProviderArgs {
            slug: Some("bright-data".into()),
            limit: None,
        })
        .await
        .unwrap();
    assert_eq!(typed, provider);

    // Failures: the words the agent gives the model.
    let unknown = failure(&datacircle, "datacircle_best_plans", r#"{"slug": "nope"}"#).await;
    assert!(
        unknown.starts_with("no API has the slug nope. datacircle_list_apis gives every API's slug."),
        "{unknown}"
    );
    assert_eq!(
        failure(
            &datacircle,
            "datacircle_best_plans",
            r#"{"slug": "Bright Data", "limit": null}"#
        )
        .await,
        "Bright Data is a provider, not an API: datacircle_provider with slug bright-data gives the APIs it sells, \
         datacircle_search_plans with its name as query its plans"
    );
    assert!(
        failure(&datacircle, "datacircle_best_plans", "{}")
            .await
            .starts_with("Give an API's slug")
    );
    assert!(
        invoke(&datacircle, "datacircle_best_plans", None)
            .await
            .unwrap_err()
            .starts_with("Give an API's slug")
    );
    assert!(
        failure(&datacircle, "datacircle_provider", r#"{"slug": "  "}"#)
            .await
            .starts_with("Give a provider's slug")
    );
    let unknown = failure(&datacircle, "datacircle_provider", r#"{"slug": "nope"}"#).await;
    assert!(unknown.ends_with("datacircle_search_plans with words of its name as query gives each plan's provider."));
    assert_eq!(
        failure(&datacircle, "datacircle_search_plans", r#"{"limit": [1]}"#).await,
        "datacircle_search_plans: a whole number"
    );
    for bad in ["[1]", "true"] {
        assert_eq!(
            failure(&datacircle, "datacircle_list_apis", bad).await,
            r#"datacircle_list_apis takes its arguments as a JSON object, like {"limit": 3}"#,
            "{bad}"
        );
    }
    assert!(
        failure(&datacircle, "datacircle_list_apis", r#"{"query": "email""#)
            .await
            .contains("no JSON")
    );
    assert_eq!(
        failure(&datacircle, "datacircle_provider", r#"{"slug": "down"}"#).await,
        "Datacircle's API answered 502: try again later"
    );
    assert!(
        failure(&datacircle, "datacircle_provider", r#"{"slug": "html"}"#)
            .await
            .starts_with("Datacircle's API answered no JSON")
    );
    let started = Instant::now();
    assert_eq!(
        failure(&datacircle, "datacircle_provider", r#"{"slug": "slow"}"#).await,
        "Datacircle's API did not answer in time: try again later"
    );
    assert!(started.elapsed() < Duration::from_secs(4));
    // One 429 waited for, as its Retry-After says; a second one given to the model.
    let started = Instant::now();
    assert_eq!(
        call(&datacircle, "datacircle_provider", r#"{"slug": "busy"}"#).await["provider"],
        "Busy"
    );
    assert!(started.elapsed() >= Duration::from_secs(1));
    assert_eq!(
        failure(&datacircle, "datacircle_provider", r#"{"slug": "full"}"#).await,
        "60 calls a minute at most"
    );
    let error = datacircle
        .provider(ProviderArgs {
            slug: Some("full".into()),
            limit: None,
        })
        .await
        .unwrap_err();
    assert_eq!(error.status(), Some(429));
    assert!(error.is_retryable());

    let down = Datacircle::builder().base_url(closed_address().await).build();
    assert!(
        failure(&down, "datacircle_list_apis", "{}")
            .await
            .starts_with("Datacircle's API could not be reached")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live() {
    if std::env::var("DATACIRCLE_LIVE").as_deref() != Ok("1") {
        return;
    }
    let datacircle = Datacircle::new();
    let apis = call(
        &datacircle,
        "datacircle_list_apis",
        r#"{"query": "email finder", "limit": 3}"#,
    )
    .await;
    assert!(apis["total"].as_u64().unwrap() >= 1, "{apis}");
    let slug = apis["apis"][0]["slug"].as_str().unwrap().to_owned();
    let best = call(
        &datacircle,
        "datacircle_best_plans",
        &json!({"slug": slug, "limit": 3}).to_string(),
    )
    .await;
    assert_eq!(best["slug"], slug.as_str());
    assert!(best["plans"][0]["perThousand"].is_number(), "{best}");
    let typed = datacircle
        .best_plans(BestPlansArgs {
            slug: Some(slug.clone()),
            limit: Some(3),
        })
        .await
        .unwrap();
    assert_eq!(typed["plans"][0]["provider"], best["plans"][0]["provider"]);
    let plans = call(
        &datacircle,
        "datacircle_search_plans",
        r#"{"api": "Email-finder", "query": "bright data", "sort": "price", "limit": 3, "offset": null}"#,
    )
    .await;
    assert!(
        plans["plans"]
            .as_array()
            .unwrap()
            .iter()
            .all(|plan| plan["provider"] == "Bright Data"),
        "{plans}"
    );
    let provider = call(
        &datacircle,
        "datacircle_provider",
        r#"{"slug": "Bright Data", "limit": 3}"#,
    )
    .await;
    assert!(
        provider["about"]
            .as_str()
            .unwrap()
            .starts_with("Bright Data has plans on"),
        "{provider}"
    );
    let wrong = failure(&datacircle, "datacircle_best_plans", r#"{"slug": "bright data"}"#).await;
    assert!(wrong.starts_with("Bright Data is a provider, not an API"), "{wrong}");
    let unknown = failure(&datacircle, "datacircle_best_plans", r#"{"slug": "no-such-api"}"#).await;
    assert!(unknown.starts_with("no API has the slug no-such-api"), "{unknown}");
    println!(
        "live: {slug} best {} at ${}; {}",
        best["plans"][0]["provider"], best["plans"][0]["perThousand"], provider["about"]
    );
}
