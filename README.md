# Crypto Research Agent (FastAPI + LangChain)

A small Python service that wraps a LangChain agent behind a FastAPI endpoint.
Given a crypto project name or ticker, the agent autonomously searches for
recent news, checks for testnet / airdrop signals, analyzes sentiment, and
returns a structured JSON report.

## Architecture

- **`app/main.py`** – FastAPI app exposing `GET /health` and `POST /research`.
- **`app/agent.py`** – LangGraph ReAct agent + a structured-output formatting
  pass that produces a strict [`CryptoReport`](app/schemas.py) JSON.
- **`app/tools.py`** – Two LangChain tools registered with the agent:
  - `web_search` – calls Tavily (default) and falls back to DuckDuckGo if the
    Tavily key is missing or the provider fails.
  - `data_parser` – cleans HTML/JSON/text blobs and extracts URLs, dates, and
    candidate headlines.
- **`app/schemas.py`** – Pydantic v2 models for the request, response, and the
  `CryptoReport` schema the agent's output is forced into.
- **`app/config.py`** – Settings loaded from environment / `.env`.

## Quickstart

```bash
# 1. Install dependencies (Python 3.10+ recommended)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure secrets
cp .env.example .env
# edit .env and set OPENAI_API_KEY (required) and TAVILY_API_KEY (recommended)

# 3. Run the API
uvicorn app.main:app --reload --port 8000
```

Open the interactive docs at http://localhost:8000/docs.

### Example request

```bash
curl -s -X POST http://localhost:8000/research \
  -H 'Content-Type: application/json' \
  -d '{"query": "Monad"}' | jq
```

### Example response (abridged)

```json
{
  "report": {
    "project": "Monad",
    "ticker": null,
    "summary": "Monad is a high-performance EVM-compatible L1 ...",
    "news": [
      {
        "title": "Monad announces testnet launch",
        "url": "https://example.com/monad-testnet",
        "source": "example.com",
        "published": "2024-11-14",
        "summary": "The team opened public testnet ..."
      }
    ],
    "airdrop": {
      "has_testnet": true,
      "has_airdrop_potential": true,
      "confidence": "medium",
      "evidence": ["Public testnet with quests open to all users"],
      "how_to_participate": "Bridge to testnet, run on-chain quests, ..."
    },
    "sentiment": {
      "overall": "bullish",
      "score": 0.6,
      "rationale": "Active testnet traction and recent funding coverage."
    },
    "sources": ["https://example.com/monad-testnet", "..."],
    "generated_at": "2025-01-01T12:00:00Z"
  },
  "trace": null
}
```

Set `"include_raw_trace": true` in the request body to also get the full
agent message transcript for debugging.

## Environment variables

See [`.env.example`](.env.example). `OPENAI_API_KEY` is required; `TAVILY_API_KEY`
is strongly recommended (sign up at https://tavily.com/). If no Tavily key is
set, the agent will fall back to DuckDuckGo for web search.

## Notes

- The agent is deterministic (`temperature=0`) and capped at
  `AGENT_MAX_ITERATIONS` tool-calling steps.
- The formatting pass uses `ChatOpenAI.with_structured_output(CryptoReport)`,
  so the HTTP response is guaranteed to validate against the schema.
- Nothing in the service persists data; every request triggers a fresh agent
  run.

---

# Welcome to GitHub

Welcome to GitHub—where millions of developers work together on software. Ready to get started? Let’s learn how this all works by building and publishing your first GitHub Pages website!

## Repositories

Right now, we’re in your first GitHub **repository**. A repository is like a folder or storage space for your project. Your project's repository contains all its files such as code, documentation, images, and more. It also tracks every change that you—or your collaborators—make to each file, so you can always go back to previous versions of your project if you make any mistakes.

This repository contains three important files: The HTML code for your first website on GitHub, the CSS stylesheet that decorates your website with colors and fonts, and the **README** file. It also contains an image folder, with one image file.

## Describe your project

You are currently viewing your project's **README** file. **_README_** files are like cover pages or elevator pitches for your project. They are written in plain text or [Markdown language](https://guides.github.com/features/mastering-markdown/), and usually include a paragraph describing the project, directions on how to use it, who authored it, and more.

[Learn more about READMEs](https://help.github.com/en/articles/about-readmes)

## Your first website

**GitHub Pages** is a free and easy way to create a website using the code that lives in your GitHub repositories. You can use GitHub Pages to build a portfolio of your work, create a personal website, or share a fun project that you coded with the world. GitHub Pages is automatically enabled in this repository, but when you create new repositories in the future, the steps to launch a GitHub Pages website will be slightly different.

[Learn more about GitHub Pages](https://pages.github.com/)

## Rename this repository to publish your site

We've already set-up a GitHub Pages website for you, based on your personal username. This repository is called `hello-world`, but you'll rename it to: `username.github.io`, to match your website's URL address. If the first part of the repository doesn’t exactly match your username, it won’t work, so make sure to get it right.

Let's get started! To update this repository’s name, click the `Settings` tab on this page. This will take you to your repository’s settings page. 

![repo-settings-image](https://user-images.githubusercontent.com/18093541/63130482-99e6ad80-bf88-11e9-99a1-d3cf1660b47e.png)

Under the **Repository Name** heading, type: `username.github.io`, where username is your username on GitHub. Then click **Rename**—and that’s it. When you’re done, click your repository name or browser’s back button to return to this page.

<img width="1039" alt="rename_screenshot" src="https://user-images.githubusercontent.com/18093541/63129466-956cc580-bf85-11e9-92d8-b028dd483fa5.png">

Once you click **Rename**, your website will automatically be published at: https://your-username.github.io/. The HTML file—called `index.html`—is rendered as the home page and you'll be making changes to this file in the next step.

Congratulations! You just launched your first GitHub Pages website. It's now live to share with the entire world

## Making your first edit

When you make any change to any file in your project, you’re making a **commit**. If you fix a typo, update a filename, or edit your code, you can add it to GitHub as a commit. Your commits represent your project’s entire history—and they’re all saved in your project’s repository.

With each commit, you have the opportunity to write a **commit message**, a short, meaningful comment describing the change you’re making to a file. So you always know exactly what changed, no matter when you return to a commit.

## Practice: Customize your first GitHub website by writing HTML code

Want to edit the site you just published? Let’s practice commits by introducing yourself in your `index.html` file. Don’t worry about getting it right the first time—you can always build on your introduction later.

Let’s start with this template:

```
<p>Hello World! I’m [username]. This is my website!</p>
```

To add your introduction, copy our template and click the edit pencil icon at the top right hand corner of the `index.html` file.

<img width="997" alt="edit-this-file" src="https://user-images.githubusercontent.com/18093541/63131820-0794d880-bf8d-11e9-8b3d-c096355e9389.png">


Delete this placeholder line:

```
<p>Welcome to your first GitHub Pages website!</p>
```

Then, paste the template to line 15 and fill in the blanks.

<img width="1032" alt="edit-githuboctocat-index" src="https://user-images.githubusercontent.com/18093541/63132339-c3a2d300-bf8e-11e9-8222-59c2702f6c42.png">


When you’re done, scroll down to the `Commit changes` section near the bottom of the edit page. Add a short message explaining your change, like "Add my introduction", then click `Commit changes`.


<img width="1030" alt="add-my-username" src="https://user-images.githubusercontent.com/18093541/63131801-efbd5480-bf8c-11e9-9806-89273f027d16.png">

Once you click `Commit changes`, your changes will automatically be published on your GitHub Pages website. Refresh the page to see your new changes live in action.

:tada: You just made your first commit! :tada:

## Extra Credit: Keep on building!

Change the placeholder Octocat gif on your GitHub Pages website by [creating your own personal Octocat emoji](https://myoctocat.com/build-your-octocat/) or [choose a different Octocat gif from our logo library here](https://octodex.github.com/). Add that image to line 12 of your `index.html` file, in place of the `<img src=` link.

Want to add even more code and fun styles to your GitHub Pages website? [Follow these instructions](https://github.com/github/personal-website) to build a fully-fledged static website.

![octocat](./images/create-octocat.png)

## Everything you need to know about GitHub

Getting started is the hardest part. If there’s anything you’d like to know as you get started with GitHub, try searching [GitHub Help](https://help.github.com). Our documentation has tutorials on everything from changing your repository settings to configuring GitHub from your command line.
