//! The four tools: each one's name, description and JSON schema, and a call by name with the arguments a model wrote.

use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

use crate::{Error, client::Client, logic};

pub(crate) const LIST_APIS: &str = "datacircle_list_apis";
pub(crate) const BEST_PLANS: &str = "datacircle_best_plans";
pub(crate) const SEARCH_PLANS: &str = "datacircle_search_plans";
pub(crate) const PROVIDER: &str = "datacircle_provider";

/// Each tool's name and description, in the order the crate gives them.
pub(crate) const ABOUT: [(&str, &str); 4] = [
    (
        LIST_APIS,
        "Lists the GTM APIs on Datacircle's sheet (https://datacircle.dev), with each API's slug, how many plans and providers it has and its best plan. Call it for an API's slug you don't know: datacircle_best_plans takes a slug, like email-finder. A provider's plans are in datacircle_search_plans and datacircle_provider.",
    ),
    (
        BEST_PLANS,
        "Gives an API's plans best first by their score out of 100 on Datacircle's benchmark (https://datacircle.dev), each with its rank, provider, plan, $ per 1,000 calls and its page. It takes an API's slug, never a provider's: a provider's plans are in datacircle_search_plans. One provider may hold several of the best plans. perThousand is a plan's price of 1,000 items in dollars, pay the plan's whole price in its currency.",
    ),
    (
        SEARCH_PLANS,
        "Searches every plan on Datacircle's sheet (https://datacircle.dev), or one API's, by provider or plan name, sorted by score, provider or price. A provider's plans: its name as query, like bright data, and sort price for its cheapest. Gives how many were found and up to limit of them. perThousand is a plan's price of 1,000 items in dollars, pay the plan's whole price in its currency.",
    ),
    (
        PROVIDER,
        "Gives the APIs one provider sells and its rank on each on Datacircle's benchmark (https://datacircle.dev), with its best plan there, its best rank first. total counts the APIs it sells, ranked those where it has a rank (its place among the API's providers, 1 the best).",
    ),
];

/// An argument a model may leave out: its type or null. OpenAI's strict tool calls, which swiftide asks for, make
/// every property required, so a model sends null for the ones it doesn't need. No `default` or bounds: strict
/// schemas take few keywords, and the tool applies them itself, as the description says.
fn optional(kind: &str, about: &str) -> Value {
    json!({ "anyOf": [{ "type": kind }, { "type": "null" }], "description": about })
}

fn object(properties: Value, required: &[&str]) -> Value {
    json!({ "type": "object", "properties": properties, "required": required, "additionalProperties": false })
}

/// A tool's arguments as a JSON schema.
pub(crate) fn parameters(name: &str) -> Value {
    match name {
        LIST_APIS => object(
            json!({
                "query": optional("string", "Words of the API's name or slug, like email or linkedin profile: the APIs that hold the most of them come first. The sheet's order when null"),
                "limit": optional("integer", "How many APIs to give, 1 to 200. 10 when null"),
            }),
            &[],
        ),
        BEST_PLANS => object(
            json!({
                "slug": { "type": "string", "description": "The API's slug, like email-finder or linkedin-profile, as datacircle_list_apis gives it" },
                "limit": optional("integer", "How many plans to give, 1 to 50. 10 when null"),
            }),
            &["slug"],
        ),
        SEARCH_PLANS => object(
            json!({
                "api": optional("string", "Only this API's plans: its name or slug, like email-finder. A provider's name goes in query, never here. Every API when null"),
                "query": optional("string", "Words that must all appear in the provider's or plan's name, like bright data. Every plan when null"),
                "sort": {
                    "anyOf": [{ "type": "string", "enum": ["score", "provider", "price"] }, { "type": "null" }],
                    "description": "score (best first, also when null), provider (A to Z) or price ($ per 1,000, lowest first)",
                },
                "limit": optional("integer", "How many plans to give, 1 to 50. 10 when null"),
                "offset": optional("integer", "How many found plans to skip first. 0 when null"),
            }),
            &[],
        ),
        _ => object(
            json!({
                "slug": { "type": "string", "description": "The provider's slug, like bright-data, or its name, like Bright Data: the name is made a slug" },
                "limit": optional("integer", "How many of its APIs to give, its best rank first, 1 to 200. 10 when null"),
            }),
            &["slug"],
        ),
    }
}

/// The argument a tool's arguments stand for when a model sends them as text alone, as small models do.
fn main_argument(name: &str) -> &'static str {
    match name {
        BEST_PLANS | PROVIDER => "slug",
        _ => "query",
    }
}

/// A tool call's arguments as the model wrote them: a JSON object, or a JSON string that is its main argument (an
/// API's words or slug, a provider's name). None, empty, `null` and `{}` are no argument.
pub(crate) fn arguments(name: &str, text: Option<&str>) -> Result<Value, Error> {
    let text = text.unwrap_or_default().trim();
    if text.is_empty() {
        return Ok(Value::Null);
    }
    match serde_json::from_str::<Value>(text) {
        Ok(Value::String(inner)) if inner.trim().is_empty() => Ok(Value::Null),
        Ok(Value::String(inner)) => {
            let mut args = Map::new();
            args.insert(main_argument(name).to_owned(), Value::String(inner.trim().to_owned()));
            Ok(Value::Object(args))
        }
        Ok(value @ (Value::Null | Value::Object(_))) => Ok(value),
        Ok(_) => Err(Error::Advice(format!(
            "{name} takes its arguments as a JSON object, like {{\"limit\": 3}}"
        ))),
        Err(error) => Err(Error::Advice(format!(
            "{name}: its arguments are no JSON ({error}): send a JSON object, like {{\"limit\": 3}}"
        ))),
    }
}

/// A model's arguments as one tool takes them: null is no argument.
fn args<T: DeserializeOwned + Default>(name: &str, arguments: &Value) -> Result<T, Error> {
    match arguments {
        Value::Null => Ok(T::default()),
        _ => serde_json::from_value(arguments.clone()).map_err(|error| Error::Advice(format!("{name}: {error}"))),
    }
}

/// Runs the tool `name` with a model's arguments, a JSON object or null.
pub(crate) async fn call(client: &Client, name: &str, arguments: &Value) -> Result<Value, Error> {
    match name {
        LIST_APIS => logic::list_apis(client, args(name, arguments)?).await,
        BEST_PLANS => logic::best_plans(client, args(name, arguments)?).await,
        SEARCH_PLANS => logic::search_plans(client, args(name, arguments)?).await,
        PROVIDER => logic::provider(client, args(name, arguments)?).await,
        _ => Err(Error::Advice(format!(
            "No Datacircle tool is named {name:?}: its tools are {LIST_APIS}, {BEST_PLANS}, {SEARCH_PLANS} and {PROVIDER}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_as_models_send_them() {
        let read = |name, text| arguments(name, Some(text)).map_err(|error| error.to_string());
        assert_eq!(
            read(BEST_PLANS, r#"{"slug": "email-finder", "limit": null}"#),
            Ok(json!({"slug": "email-finder", "limit": null}))
        );
        assert_eq!(
            read(BEST_PLANS, r#""email-finder""#),
            Ok(json!({"slug": "email-finder"}))
        );
        assert_eq!(read(PROVIDER, r#"" Bright Data ""#), Ok(json!({"slug": "Bright Data"})));
        assert_eq!(
            read(SEARCH_PLANS, r#""bright data""#),
            Ok(json!({"query": "bright data"}))
        );
        for none in ["", "  ", "null", r#""""#] {
            assert_eq!(read(LIST_APIS, none), Ok(Value::Null), "{none:?}");
        }
        assert_eq!(arguments(LIST_APIS, None).ok(), Some(Value::Null));
        assert!(read(LIST_APIS, "[1]").is_err_and(|words| words.contains("a JSON object")));
        assert!(read(LIST_APIS, r#"{"query": "email""#).is_err_and(|words| words.contains("no JSON")));
    }
}
