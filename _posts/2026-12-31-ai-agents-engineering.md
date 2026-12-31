---
layout: post
title: "Are we Becoming Managers of AI Agents?"
---

![Illustration of a software engineer working with AI coding agents](/img/ai-agents/ai-coding-agents-illustration.png)

A little over two years ago, I wrote about the [perils and promises of AI](https://neuralpensieve.github.io/2024/10/20/perils-and-promises-of-ai.html). I went back and read it recently, and I still agree with most of what I wrote. This part, however, made me smile.

> AI is set to empower engineers, scientists, and creators to achieve even greater accomplishments, and we will surely never long for the past (apart from the inevitable nostalgia).

Well, aren't we experiencing that nostalgia of writing code manually already!

What I hadn't anticipated was how quickly the way I work as a software engineer would change, even within one year. At the beginning of 2026, I was sitting in front of my computer clicking 'Accept' so an agent could keep working. Now I sometimes have several agents working across different projects. It has started to remind me of my days as a manager—but we're not quite there yet.

## 2023: A Little Help With the Easy Stuff

Back in 2023, when I was working at Amazon, my use of AI was pretty limited. I might ask it to write a simple function, like how to plot something, and then use that in my code. It was helpful for small tasks, but it wasn't involved in coming up with the idea, planning the work, or scaffolding the project. I was still doing those things myself. I remember I didn't have access to ChatGPT through work, so I used my personal account and didn't share any code or data with AI.

## 2024: I was on a break!

I can't say I used AI much in 2024, as I took a break from work and spent much of the year traveling with my family! While AI was busy evolving, I was busy seeing the world. I wrote about that adventure in my [mini-retirement post](https://neuralpensieve.github.io/2026/02/15/mini-retirement.html).

## 2025: An Assistant, but I Was Still Driving

During my break, I started exploring reinforcement learning and generative AI, and building personal projects. By mid-to-late 2025, AI had become a much bigger part of that process. I would choose a problem and think through how I wanted to tackle it, while using AI to brainstorm ideas and solutions, research, plan, scaffold, write code, and debug.

When I worked on [teaching an AI to play Hokm](https://neuralpensieve.github.io/2025/09/12/hokm-rl.html), I started with a detailed implementation plan. With LLM assistance, I got to code completion and training readiness in two days, producing around 6,000 lines of code. I had initially estimated one to two weeks. That was a huge difference!

But the way I worked was still very manual. I wasn't using agentic coding tools yet. I would ask a model to write a function or a piece of code, copy and paste it into my codebase, and move things around myself. When something didn't work, I would consult the AI, share details or screenshots, and try to figure out what was going on.

In my [text-based games project](https://neuralpensieve.github.io/2025/08/26/rl-llm-textworld.html), I described working with several LLMs as having junior and senior colleagues—but never quite knowing which one I was talking to! I often asked one model for a solution and another to critique it, then went back and forth. I also reviewed the changes and tried to understand the generated code.

AI helped me move faster, but I was still putting the pieces together and only focusing on one project at a time. I knew where things were and had a clear idea of the overall flow.

## Early 2026: Agentic Coding, With Close Supervision

At the beginning of 2026, working as an AI engineer at NVIDIA, my workflow began to change again. At first, agentic coding in an IDE felt like a better version of what I had been doing before. The AI could write much more of the code and work directly in the project, but I was still looking at the code and diffs, running commands and experiments, and checking logs. I was working in the familiar VS Code environment, and I still felt fairly close to the implementation. But even then, working in a new large codebase using AI didn't give me a good opportunity to dive deep into every detail of the repo, as the AI was able to navigate the code much faster than I would.

Planning involved a lot of back and forth. I would ask an agent to write a plan, read it, ask questions, and sometimes give it to several other agents for review. I didn't find the first plan reliable enough, and multiple rounds helped me trust it more. Then I would break the project into smaller pieces and work through them.

But there was a frustrating limitation: for a while, I had to sit there and keep accepting steps so the agent could continue. I couldn't really walk away and focus on something else for long.

Auto mode changed that. The first week I could let an agent run without repeatedly approving steps was a revelation: I could actually divide my attention between projects.

## Later in 2026: Working Across Projects

What changed was that I switched to Codex/Claude Code. I can now work on three, four, or even five projects at once. One agent might be reviewing a PR, another debugging, and another helping with planning or ideation. They can work in separate worktrees within the same repository, and I can check in as they make progress. Not every project needs the same level of engagement.

But all that context switching comes at a cost. Going back and forth between agents and projects is tiring, and I find it harder to go deep into one area when my attention keeps getting pulled elsewhere. When I was focused on a single project—thinking through it, planning it, and writing the code myself—I enjoyed that sustained focus. Working with several agents brings a different kind of fatigue that I didn't anticipate.

I also return to agents associated with particular projects. They have context about what I've been doing, and they're getting better at managing large amounts of context and memory. That isn't the same thing as continual learning, but it's still a big change from restarting chats when they became too long or lost track of the conversation.

As agentic coding got better, I started using tools like Codex and Claude Code more, and found myself looking at the code less and less. With all these worktrees, sometimes I don't even know where the code for a project is anymore! I ask agents to run experiments instead of launching them myself, and for a prototype, I may never look at the code at all.

I've also changed how I plan. I still ask agents to review plans, but I don't do it as religiously as I did earlier in the year. Sometimes moving ahead, finding out that something doesn't work, and fixing it is faster than going through many rounds of planning first.

My AI usage, as measured in dollars, also grew rapidly in the first few months of the year. But after that initial jump, it largely leveled off, with occasional spikes. That's been my experience, even as I hear about much higher usage at the top AI labs.

## What Reminds Me of Managing a Team

At the beginning of 2026, I could already see where this might lead: even as an individual contributor, I might end up managing AI agents. By the end of the year, that idea feels much more tangible. I spend more time giving agents direction, discussing plans, checking progress, and reviewing results, rather than implementing every step myself.

I've been a manager before, and I rarely looked at the code my team wrote. We had weekly one-on-ones and team meetings to discuss the work. The analogy isn't perfect: agents still need frequent check-ins for much of my work, and they can follow a mistaken instruction without pushing back. But I can see aspects of management life beginning to appear in how I work with agents.

## Why I Still Can’t Leave It All to AI

The more code AI writes, the harder it can be for me to understand the whole project. Before, I was familiar with the nooks and crannies of a repository and how the components connected. That's harder in a large AI-written repo: in my experience, the code can be verbose and different from how a human would write it, and repositories can grow very quickly.

In my 2025 text-game post, I wrote that when developing a large project, you need to understand all the code the LLM generates. Today, I may never look at the code for a prototype. That doesn't mean I've stopped caring about understanding the work: a quick experiment and a change to a shared repo don't necessarily need the same scrutiny. For a pull request, I still review the changes: which files are being touched, and is the agent reinventing the wheel? But as AI writes more code, I find it harder to maintain the same understanding of the whole repo I used to have. I still need to understand its architecture and important components, and I don't think agents are ready to manage repositories without oversight - yet.

Understanding the code is only part of it. I once made a typo and specified the wrong repository in my prompt. What I asked for didn't make sense there, but instead of correcting me, or asking for clarification, the agent took my request as the source of truth and started changing the repo to make it happen.

This is what I mean when I say AI often lacks *backbone*: it can follow my instructions when it should question an assumption first. And despite all the progress I've seen in what agents can do, I don't think they've gotten much better at "pushing back".

That's one reason I think we still need humans in the loop: someone has to take a hard look at the work, challenge assumptions, and say when something doesn't make sense. Agents try to justify most things. So for now, I can't rely on them to provide that scrutiny consistently.

## What I Don't Miss, and What I Do

Let's start with what I don't miss. Setting up environments, dealing with dependency issues, writing boilerplate code, and spending days tracking down the root cause of a problem were not my favorite parts of the job. AI can often bring together information and help diagnose an issue much faster than I could on my own. Things that might have taken multiple days can sometimes be investigated in an hour.

But I do miss spending days thinking through a problem, whiteboarding a design, writing and polishing the code, and finally seeing it work. Some of that time was friction, but a lot of it was joy.

Now I can describe an idea to an agent and have a prototype to try within minutes, with thousands of lines of code that would have taken me days to write. That's amazing! You could say I can still build it all myself—and yes, I can. But when I can get to a working prototype so much faster, it's hard to ignore that option.

And I'm still building with AI: I can have an idea, direct the work, and see it come to life much faster. There's joy in that too, even if it's different from building every piece myself.

## Where Could This Go?

My goal here isn't to predict the future of software engineering. Plenty of people are already doing that, and I don't think I have a unique perspective! But looking at how my own work has changed, there are a few things I'm curious about.

### How independent could agents become?

One metric I'd like to watch is how long an agent can work independently on day-to-day engineering tasks and produce meaningful results before it needs a check-in—not just run for hours on a flashy demo. In my experience, agents can now sometimes work for many minutes or even hours. I expect that useful independent time to increase quite a bit in 2027.

If they can eventually work for a full day or more on most of my work, they might feel more like direct reports: I could check in once a day or every few days, with different agents focused on different projects. I can also imagine a near future where I review results instead of creating and reviewing PRs. We're still some way from that: it would take judicious testing, reliable CI/CD, and probably more that we haven't figured out yet. I've heard that [the Claude Code team no longer does human PR reviews](https://youtu.be/8dHMivj4wmA?si=uXHMerAY9U7syUot), so perhaps this will become more common.

### More work—or fewer jobs?

If agents can do more, will we need fewer software engineers? I don't know. So far, being able to do more has meant taking on more work, not less. It reminds me of [Jevons' paradox](https://cdn.openai.com/pdf/the-ai-jobs-transition-framework_report.pdf): making something cheaper or more efficient can create demand for more of it. Maybe easier software development will lead us to build more—but that doesn't necessarily mean more engineering jobs.

I'm also curious whether my token use will grow exponentially as agents become more capable. My usage measured in dollars has largely leveled off, but that alone doesn't tell me how token volume has changed.

### What happens to the work I enjoy?

I can already see my role changing as agents take on more of the work. What I'm curious about is whether that will give me more room to think deeply—or simply more things to keep track of. My bet is that it will be the latter.
