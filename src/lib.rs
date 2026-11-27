//! Four [Swiftide](https://github.com/bosun-ai/swiftide) agent tools on Datacircle's open API: find the best GTM APIs.
//!
//! We benchmark all the GTM APIs and we put the results on our website, <https://datacircle.dev>. The API needs no key
//! and no account: <https://api.datacircle.dev/v1> (its spec: <https://api.datacircle.dev/v1/openapi.json>).
//!
//! | Tool | Call | What it gives |
//! |---|---|---|
//! | `datacircle_list_apis` | `GET /apis` | every API on the sheet, its slug and its best plan |
//! | `datacircle_best_plans` | `GET /apis/{slug}/best` | an API's plans, best first |
//! | `datacircle_search_plans` | `GET /plans` | plans by API, provider or plan name, by score, name or price |
//! | `datacircle_provider` | `GET /providers/{slug}` | the APIs one provider sells and its rank on each |
//!
//! [`Datacircle::tools`] gives them as Swiftide [`Tool`]s for an agent's `tools`, beside an app's own, on any of its
//! LLMs; [`Datacircle`] is a [`ToolBox`] too, for `add_toolbox`. A tool answers with the API's JSON. A call that gives
//! no data is a [`ToolError`] whose words say what to send instead: the agent hands them to the model, which calls
//! again, as with any tool's error.
//!
//! ```no_run
//! use swiftide::{agents::Agent, integrations::openai::OpenAI};
//! use swiftide_datacircle::Datacircle;
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let openai = OpenAI::builder().default_prompt_model("gpt-5-mini").build()?;
//! let mut agent = Agent::builder()
//!     .llm(&openai)
//!     .tools(Datacircle::new().tools())
//!     .build()?;
//! agent.query("Which email finder API is the best?").await?;
//! # Ok(())
//! # }
//! ```

// The README's examples, compiled as doc tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

mod client;
mod error;
mod logic;
mod tools;

pub use client::BASE_URL;
pub use error::Error;
pub use logic::{BestPlansArgs, ListApisArgs, ProviderArgs, SearchPlansArgs};

use std::{borrow::Cow, sync::Arc, time::Duration};

use async_trait::async_trait;
use serde_json::Value;
use swiftide_core::{
    AgentContext,
    chat_completion::{Tool, ToolBox, ToolCall, ToolOutput, ToolSpec, errors::ToolError},
};

/// The four tools' names, in the order the crate gives them.
pub const NAMES: [&str; 4] = [
    tools::LIST_APIS,
    tools::BEST_PLANS,
    tools::SEARCH_PLANS,
    tools::PROVIDER,
];

/// Datacircle's open API: its tools as Swiftide takes them, and its calls. Cheap to clone: its clones, and the tools
/// it gives, share one HTTP client.
#[derive(Clone, Debug)]
pub struct Datacircle {
    client: Arc<client::Client>,
}

impl Default for Datacircle {
    fn default() -> Self {
        Self::new()
    }
}

impl Datacircle {
    /// Calls [`BASE_URL`], each call waiting 30 s at most.
    pub fn new() -> Self {
        Self::builder().build()
    }

    /// Sets where the tools call, and how long a call may take.
    pub fn builder() -> DatacircleBuilder {
        DatacircleBuilder::default()
    }

    /// The four tools, for an agent builder's `tools` beside an app's own.
    pub fn tools(&self) -> Vec<Box<dyn Tool>> {
        NAMES
            .iter()
            .filter_map(|name| self.tool(name))
            .map(Tool::boxed)
            .collect()
    }

    /// One of the four by its name, like `datacircle_best_plans`; `None` for another name.
    pub fn tool(&self, name: &str) -> Option<DatacircleTool> {
        let (name, about) = tools::ABOUT.iter().find(|(known, _)| *known == name)?;
        Some(DatacircleTool {
            name,
            about,
            client: Arc::clone(&self.client),
        })
    }

    /// `datacircle_list_apis`: the APIs on the sheet, those whose name holds the most of `query`'s words first.
    pub async fn list_apis(&self, args: ListApisArgs) -> Result<Value, Error> {
        logic::list_apis(&self.client, args).await
    }

    /// `datacircle_best_plans`: an API's plans, best first.
    pub async fn best_plans(&self, args: BestPlansArgs) -> Result<Value, Error> {
        logic::best_plans(&self.client, args).await
    }

    /// `datacircle_search_plans`: the plans of every API or one, by provider or plan name.
    pub async fn search_plans(&self, args: SearchPlansArgs) -> Result<Value, Error> {
        logic::search_plans(&self.client, args).await
    }

    /// `datacircle_provider`: the APIs one provider sells and its rank on each, its best rank first.
    pub async fn provider(&self, args: ProviderArgs) -> Result<Value, Error> {
        logic::provider(&self.client, args).await
    }
}

/// The four tools as a toolbox, for an agent builder's `add_toolbox`.
#[async_trait]
impl ToolBox for Datacircle {
    async fn available_tools(&self) -> anyhow::Result<Vec<Box<dyn Tool>>> {
        Ok(self.tools())
    }

    fn name(&self) -> Cow<'_, str> {
        Cow::Borrowed("Datacircle")
    }
}

/// One of the four tools, a Swiftide [`Tool`]: its name, its description and its arguments' JSON schema in its
/// [`ToolSpec`], and its call, which answers the API's JSON.
#[derive(Clone, Debug)]
pub struct DatacircleTool {
    name: &'static str,
    about: &'static str,
    client: Arc<client::Client>,
}

#[async_trait]
impl Tool for DatacircleTool {
    /// The API's JSON as text, or a [`ToolError`] whose words, the agent's message to the model, say what to send
    /// instead: they count toward the agent's `tool_retry_limit` as any tool's error does.
    async fn invoke(&self, _context: &dyn AgentContext, tool_call: &ToolCall) -> Result<ToolOutput, ToolError> {
        let answer = match tools::arguments(self.name, tool_call.args()) {
            Ok(arguments) => tools::call(&self.client, self.name, &arguments).await,
            Err(error) => Err(error),
        };
        answer
            .map(|answer| ToolOutput::text(answer.to_string()))
            .map_err(ToolError::unknown)
    }

    fn name(&self) -> Cow<'_, str> {
        Cow::Borrowed(self.name)
    }

    fn tool_spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name.to_owned(),
            description: self.about.to_owned(),
            parameters_schema: schemars::Schema::try_from(tools::parameters(self.name)).ok(),
        }
    }
}

/// Builds a [`Datacircle`]: where it calls and how long a call may take.
#[derive(Debug, Default)]
pub struct DatacircleBuilder {
    base_url: Option<String>,
    timeout: Option<Duration>,
    http: Option<reqwest::Client>,
}

impl DatacircleBuilder {
    /// The API's address, [`BASE_URL`] when left out.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// How long one call may take, 30 s when left out. A 429 is waited for once on top of it, as its Retry-After
    /// says, a minute at most.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// An HTTP client of the app's own (its proxy, its TLS): its own timeout then holds, [`Self::timeout`] none.
    pub fn http_client(mut self, http: reqwest::Client) -> Self {
        self.http = Some(http);
        self
    }

    /// The [`Datacircle`] these settings make.
    pub fn build(self) -> Datacircle {
        let base = self
            .base_url
            .unwrap_or_else(|| BASE_URL.to_owned())
            .trim_end_matches('/')
            .to_owned();
        let http = self.http.unwrap_or_else(|| {
            reqwest::Client::builder()
                .timeout(self.timeout.unwrap_or(Duration::from_secs(30)))
                .build()
                .unwrap_or_default()
        });
        Datacircle {
            client: Arc::new(client::Client::new(base, http)),
        }
    }
}
