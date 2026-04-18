# Design Spec: `deep-learner` Skill

## 1. Overview
`deep-learner` is a universal pedagogical skill designed to transform an AI agent into a rigorous, systematic tutor for any subject. It leverages the "Syllabus, Roadmap, Guardrails" (S.R.G.) architecture and integrates the **Feynman Technique** as a mandatory cognitive gate for progress.

## 2. Core Components

### 2.1 Deep Profiling (Initialization)
Upon activation, the agent must not generate a plan immediately. It must conduct a "Deep Interview" to determine:
- **Goal & Depth**: Career/Exam (Detail-oriented) vs. Interest (Core concepts).
- **Resource Constraints**: Hardware availability, Time commitment (hours/day).
- **Knowledge Baseline**: A diagnostic question to calibrate the starting point.

### 2.2 Scaffolding (File Structure)
All files are created in the **workspace root** to ensure maximum agent visibility:
- `plan.md`: The hierarchical syllabus with "Exit Criteria" for each node.
- `roadmap.md`: A trackable task list that enforces the "Feynman Gate".
- `GEMINI.md`: The "Tutor Constitution" (Behavioral rules: no spoon-feeding, strict audits).
- `feynman.md`: A tree-structured repository of the user's plain-language explanations.
- **Directories**: `Labs/` (Practice), `Notes/` (Theory), `Artifacts/` (Outputs).

### 2.3 The Feynman Gate (Audit)
A mandatory step before marking any task as complete in `roadmap.md`.
- **Persona Switch**: The Agent adopts a "Curious but Logical Novice" persona.
- **Protocol**:
    1. User explains the concept in plain language.
    2. Agent probes for logical gaps and "why" questions.
    3. If failed: Agent guides back to source material and adds a "Review" task.
    4. If passed: The refined explanation is saved to `feynman.md`, and the task is checked.

## 3. Tooling & Logic
- **Triggers**: Explicitly requested (e.g., "Start deep-learner: [Subject]") or suggested when a user starts a long learning journey.
- **Adaptability**: Must work for any domain (Coding, Science, Art, Humanities).

## 4. Success Criteria
- The user can explain complex concepts to a non-expert.
- The `plan.md` adapts dynamically to the user's pace and failures.
- A permanent, high-quality personal knowledge base is built in `feynman.md`.
