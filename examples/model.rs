//! A Swiftide agent with the four tools on a model of an OpenAI-compatible server, like a local Ollama, printing each
//! message of its run:
//!
//! ```sh
//! OLLAMA_ENDPOINT=http://127.0.0.1:11434 cargo run --example model -- <ollama|openai> qwen2.5:3b "Which email finder API is best?"
//! ```
//!
//! `ollama` takes swiftide's Ollama client, `openai` its OpenAI client on the same server (its key in OPENAI_API_KEY,
//! or none).

use std::env;

use swiftide::{
    agents::Agent,
    integrations::{ollama::Ollama, ollama::config::OllamaConfig, openai::OpenAI, openai::OpenAIConfig},
};
use swiftide_datacircle::Datacircle;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let client = args.next().unwrap_or_else(|| "ollama".to_owned());
    let model = args.next().unwrap_or_else(|| "qwen2.5:3b".to_owned());
    let question = args
        .next()
        .unwrap_or_else(|| "Which email finder API is the best? Name its provider and price.".to_owned());
    let base = format!(
        "{}/v1",
        env::var("OLLAMA_ENDPOINT")
            .unwrap_or_else(|_| "http://127.0.0.1:11434".to_owned())
            .trim_end_matches('/')
    );

    let mut builder = Agent::builder();
    builder
        .tools(Datacircle::new().tools())
        .system_prompt("Answer from the Datacircle tools' answers. Call a tool before you answer.")
        .on_new_message(|_, message| {
            println!("--- {message:.600}");
            Box::pin(async { Ok(()) })
        })
        .limit(6);
    if client == "openai" {
        let config = OpenAIConfig::new()
            .with_api_base(&base)
            .with_api_key(env::var("OPENAI_API_KEY").unwrap_or_default());
        let openai = OpenAI::builder()
            .client(async_openai::Client::with_config(config))
            .default_prompt_model(&model)
            .build()?;
        builder.llm(&openai);
    } else {
        let mut config = OllamaConfig::default();
        config.with_api_base(&base);
        let ollama = Ollama::builder()
            .client(async_openai::Client::with_config(config))
            .default_prompt_model(&model)
            .build()?;
        builder.llm(&ollama);
    }
    let mut agent = builder.build()?;
    agent.query(question).await?;
    Ok(())
}
