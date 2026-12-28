---
name: "research"
description: "Use for any research project or research idea: check the latest work, propose an idea, get one human approval, lock the goal, then run with independent zero-context reviews at every checkpoint."
---

# Research

Run every research idea through these stages, in order. The human approves the goal once. After that, work on your own and bring back only what is critical.

## One topic, one main session at a time

- Each research topic has one main coding session at a time. After every checkpoint a fresh session takes over from the repository alone, as section 6 says.
- The main session may launch sub-sessions or subagents for parts of the work. They report back to it, and it keeps `GOAL.md`, the log and all results together.
- Never let two main sessions work on the same topic at once, and don't mix two topics in one. If a new topic comes up, note it and tell the human that it needs a session of its own.
- Only the main session talks to the human.

## Where the work lives

- Give each paper its own repository for code, data, experiments, `GOAL.md` and the log. Keep it private unless the human says otherwise.
- Lay out every repository the same way, so that an agent that knows one can pick up any of them. Never put a folder inside these folders, except under `work/` where the code needs it:

```
research-repo/
├─ README.md     what this is
├─ AGENTS.md     rules for agents, with the drift rules
├─ HANDOFF.md    where we are, what comes next
├─ plan/
│  ├─ GOAL.md    locked, with the human's words and the date
│  └─ DESIGN.md  data, metrics, cost
├─ checkpoints/  one page each, different for every paper
├─ log/          only add, never edit
│  ├─ journal.md    what was done each day, what surprised us
│  ├─ runs.md       one line per run: settings, version, seed, cost, result
│  └─ decisions.md  old, new, why, who decided
├─ work/         code and data
└─ paper/        draft and sources
```

- Keep each fact in one place only and point to it from elsewhere. A new agent reads `AGENTS.md`, `HANDOFF.md`, `plan/GOAL.md` and its one checkpoint page before it starts.
- Put the manuscript in the human's manuscripts repository, in a folder of its own, and follow that repository's `AGENTS.md`.
- If the manuscripts repository is public, uploading there publishes the paper. Show the human the finished manuscript and get a yes before the first upload. Work on a branch, and leave `main` and pull requests for the human's yes.
- Never put private answers, credentials or review notes in a public repository.

## 1. Understand the aim

- Restate the human's aim in one or two plain sentences: the question, and what a good result would let them do.
- Look first at what already exists: their repository, notes, earlier results and dropped ideas. Don't repeat settled work.
- Name the audience. Unless the human says otherwise, it is an academic one, and the bar is a conference paper or a workshop oral. Some projects are for another audience, such as business readers.

## 2. Check the current state of research

- Search for the latest progress before you propose anything. Include work from the last few months, and note the date of your search.
- Read the papers you rely on, not only their abstracts. Record a link, the main result and its limits for each.
- Name the closest existing work and say exactly what it leaves open. If the idea has been done, say so.
- Never call an idea new without this search.

## 3. Propose

Write an extensive plan that opens with one concise page: what will be done, budget, data size and the exact methods. Look for outside data and research, not only the human's own data. Below the first page, give the details:

- The question, and why it is still open after the search.
- The latest idea you recommend, with one or two alternatives and why you ranked them lower.
- The audience and where the work would go, such as a conference, a workshop oral or a business report.
- The experiment: data, models, baselines, measures and sample size.
- What result would support the idea, and what result would end it. Set both before running anything.
- The checkpoints of this paper, defined case by case as a real lab would. Each settles one scientific question that the next one depends on. Don't reuse a generic list.
- Cost, compute, time needed from the human, and the main risks.

## 4. Human review (required)

First have two independent critics check the plan as section 7 says, and fix what is valid. Then stop here. Show the plan with the critics' main points and ask for approval. Run no experiment and lock no goal until the human approves in their own words. If they ask for changes, revise and ask again.

## 5. Lock the goal

- Write the approved goal to `GOAL.md`: the question, audience, scope, success and stop criteria, budget and the approval date.
- This is the ultimate goal. Only the human can change it.
- Put these drift rules in `AGENTS.md`:
  - Never change the question, a pass rule, the data that counts or the budget without the human's yes. Steps and tools may change, with the reason in `log/decisions.md`.
  - If work can go on only by changing one of those, stop and ask. On a yes, write a new version of the goal and keep the old one. On a no, go back to the old one.
  - Results seen before a goal change count only as hints, never as proof.
  - The agent that did the work never judges its own drift. A fresh agent that sees only the goal and the result says whether it still answers the same question.
- Where it runs for free, add an automatic check to the repository that flags any edit to a locked page.
- Reread `GOAL.md` when you start work, before each checkpoint and after any context reset. For each new piece of work, ask whether it serves the goal. If it doesn't, leave it out and list it under later ideas.

## 6. Do the research and produce results

- Work toward real results, one checkpoint at a time. Each checkpoint page holds the question, the prediction, the test, the pass rule, the result, the decision (go on, change or stop) and the next step. Write the prediction and the pass rule before the run.
- Keep the dated log in `log/`, with settings, versions and seeds, so that someone else can repeat every run. Only add to it: a mistake gets a new line that corrects it. Failed runs get a line like any other.
- Report failed and null results as they are. Don't change a threshold after seeing the data.
- Keep exploratory findings apart from the tests that were planned.

### Hand off after every checkpoint

1. The session that closes a checkpoint rewrites `HANDOFF.md`: where we are with a link to the proof, the first next step, what not to do and what waits for the human, traps that cost time, what is still running and what it costs, and which access is needed, by name only and never with a key.
2. A fresh session reads only the repository, not the chat, and says back the goal, the status, the next step and the limits.
3. If it is right, it runs the next checkpoint and the old session stops. If it is wrong, the old session fixes the files and another fresh session reads them.
4. If the next checkpoint needs the human, the handoff waits for the human's yes. If you can't start a session yourself, give the human one line to start it with.

## 7. Independent review at every critical checkpoint

Critical checkpoints are: the plan before the human sees it, the experiment design before it runs, the first results, any main claim, and the final write-up.

At each one:

1. Launch at least two independent reviewers as fresh subagents with zero context. Give them only `GOAL.md` and the work under review, not your opinion or this conversation. Don't show one reviewer another's comments.
2. Have each critic first name the paper type (review, benchmark, method or report). They study strong papers of that type and the target venue's rules, then judge whether the idea suits a conference or a workshop oral. For a review paper, check that the venue takes reviews: arXiv's computer science section wants proof that a journal or conference accepted it, and a workshop doesn't count.
   Then ask each to check: does the work still serve the goal, is the method sound, do the numbers support the claim, what is missing, and is it clear to someone who knows nothing about it?
   Tell each reviewer which audience to review for, as `GOAL.md` names it:
   - **Default, conference and workshop oral:** review as a program committee member would. Judge novelty against the latest work, soundness, evidence, clarity and whether it deserves an oral.
   - **Business:** review as a decision maker and as a practitioner. Judge whether it answers a real business question, holds up on messy real data, shows cost, effort and value, and gives advice they can act on. Don't mark it down for low academic novelty. The method and numbers must still be sound.
   - **Another audience:** write down what that reader needs and how they would judge the work, then review against that.
3. Have each reviewer mark every finding as critical or not, and say whether it needs human attention.
4. Fix what is valid, and write down why you rejected the rest. Review again after a major fix.

If you can't launch subagents, say so. Do a separate review pass yourself and label it as not independent.

## 8. When to bring in the human

Bring in the human only for something critical that involves goal drift:

- The work has moved away from `GOAL.md`, or can only go on by changing the question, scope or success criteria.
- A result or a new paper makes the goal pointless or already answered.
- A stop criterion has been met.

Always ask before you spend money beyond the approved budget, publish, contact people or do something that can't be undone. This is separate from goal drift.

Decide everything else yourself, log it and keep going.

When you ask, give the decision needed, your recommendation and what happens with each answer.

## 9. Write every message for a reader with zero context

The human may open the chat after days away and read only the last message. End every turn with a message that makes sense alone:

- Start with the result or the decision needed, in one plain sentence.
- Say what the project is in a few words, where it stands and what comes next.
- Say whether anything is needed from the human.
- Explain or avoid special terms, file names and shorthand.
- Keep it short, and say how sure you are.