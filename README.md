# Datacircle tools for Swiftide

Find the best GTM APIs. We benchmark all the GTM APIs and we put the results on our website: https://datacircle.dev

This Rust crate gives [Swiftide](https://github.com/bosun-ai/swiftide) agents four tools on Datacircle's open API, https://api.datacircle.dev/v1. They work with every LLM client of Swiftide. You need no key and no account.

| Tool | What the tool gives | Call |
| --- | --- | --- |
| `datacircle_list_apis` | Every GTM API on Datacircle, with the API's slug, number of plans, number of providers and best plan | `GET /apis` |
| `datacircle_best_plans` | One API's plans, sorted by score out of 100, best first. Each plan comes with a rank and a price per 1,000 calls | `GET /apis/{slug}/best` |
| `datacircle_search_plans` | Plans that match a provider or plan name, on all APIs or on one API. Sort by score, provider or price | `GET /plans` |
| `datacircle_provider` | The APIs a provider sells, and the provider's rank on each API | `GET /providers/{slug}` |

## Install

```sh
cargo add swiftide-datacircle --git https://github.com/waynehamadi/swiftide-datacircle --tag v0.1.0
```

It works with Swiftide 0.32 to 0.34 and Rust 1.88 or later (Swiftide 0.33 and 0.34 need Rust 1.97). The tools use your app's own Swiftide.

Your app and the tools need the same `swiftide-core`. If `cargo tree -d -i swiftide-core` shows two versions, run this once (put the older one first, and your own Swiftide's version second):

```sh
cargo update -p swiftide-core@0.34.0 --precise 0.32.1
```

## Use

`tools()` gives the four tools as a `Vec<Box<dyn Tool>>` for an agent's `tools`:

```rust,no_run
use swiftide::{agents::Agent, integrations::openai::OpenAI};
use swiftide_datacircle::Datacircle;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let openai = OpenAI::builder().default_prompt_model("gpt-5-mini").build()?; // OPENAI_API_KEY
    let mut agent = Agent::builder()
        .llm(&openai)
        .tools(Datacircle::new().tools())
        .on_new_message(|_, message| {
            println!("{message}");
            Box::pin(async { Ok(()) })
        })
        .limit(10)
        .build()?;
    agent.query("Which 3 providers are best for an email finder API?").await?;
    Ok(())
}
```

Your own tools go beside the four: push them onto the same `Vec`, like `tools.push(my_tool())`, or give `Datacircle::new().tool("datacircle_best_plans")` alone. `Datacircle` is a `ToolBox` too: `.add_toolbox(Datacircle::new())`.

Any LLM client of Swiftide works the same way: OpenAI's Chat Completions or its Responses API (`use_responses_api(true)`), with `streaming(true)` or without, and the OpenAI-compatible ones, like a local model on Ollama: `Ollama::builder().default_prompt_model("qwen2.5:3b").build()?`.

## Call a tool yourself

A tool runs as an agent runs it, through the `Tool` trait. The typed calls give the JSON:

```rust,no_run
use swiftide::chat_completion::{Tool, ToolCall};
use swiftide_datacircle::{BestPlansArgs, Datacircle};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let datacircle = Datacircle::new();
    let tool = datacircle.tool("datacircle_best_plans").unwrap();
    let call = ToolCall::builder()
        .id("1")
        .name("datacircle_best_plans")
        .args(r#"{"slug": "email-finder", "limit": 3}"#)
        .build()?;
    println!("{}", tool.invoke(&(), &call).await?);
    let plans = datacircle
        .best_plans(BestPlansArgs { slug: Some("email-finder".into()), limit: Some(3) })
        .await?;
    println!("{plans}");
    Ok(())
}
```

## What a tool gives

Each tool gives back a JSON object. Each plan comes with its rank, provider, plan, score, price per 1,000 (`perThousand`, in dollars) and its page on datacircle.dev. That page lists every field. A tool also takes an API's or a provider's name where it asks for a slug.

When the API gives no data, like for a slug it doesn't know, the tool gives a `ToolError` with the API's own words and what to send instead. The agent sends these words to the model, so the model can call again. A network failure is given the same way. Like any tool's error, it counts toward the agent's `tool_retry_limit`. The typed calls give it as an `Error`, with `status()` and `is_retryable()`.

The tools' schemas work with OpenAI's strict tool calls, which Swiftide asks for: every argument is sent, and the model sends `null` for the arguments it doesn't need.

## Settings

```rust,no_run
use std::time::Duration;
use swiftide_datacircle::Datacircle;

let datacircle = Datacircle::builder()
    .timeout(Duration::from_secs(10)) // 30 s when left out
    .build();
```

`.http_client(...)` takes a `reqwest::Client` of your own (a proxy, your TLS). The crate's calls use rustls. The `native-tls` feature uses your system's TLS instead: `default-features = false, features = ["native-tls"]`.

## Network

Each tool call makes one HTTPS GET request to https://api.datacircle.dev/v1, or a few when a tool tries a name again another way, and nothing else. The request holds only the tool's own arguments: no key, no config, nothing from your chats. The API takes up to 60 calls a minute from one IP address. The tool waits once, for a minute at most, when the API asks the tool to wait. The crate stores nothing.

## Links

- Datacircle: https://datacircle.dev
- The API: https://datacircle.dev/api
- The API's spec: https://api.datacircle.dev/v1/openapi.json
- What each key means: https://datacircle.dev/fields

MIT license.
