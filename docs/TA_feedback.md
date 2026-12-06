# TA feedback and design decisions

The TA's main advice on our proposal was to keep the scope tight and make the evaluation concrete. We took that as
the guiding principle when turning the proposal into a working system. Below are the main decisions and trade-offs
we made along the way, and why.

## Scope

**One race instead of "a circuit such as Silverstone or COTA".** The proposal named Silverstone and COTA as
examples. When we looked at the data, we chose the 2024 Bahrain GP instead: it was completely dry and had no Safety
Car, VSC or red flag, and all 20 cars finished. That matches the scenario the proposal describes almost exactly and
lets us use nearly every lap of every driver. The 2023 Bahrain GP is used only to check whether the fitted tyre
model carries over to another year.

**SOFT vs HARD only.** Nobody raced the MEDIUM tyre in 2024 Bahrain, so we have no data to model it and left it out
of the decision space. The comparison is therefore between SOFT/HARD strategies.

**Live data left out.** The proposal listed live race data as an optional extension. We kept the evaluation fully
offline: a historical race is replayed lap by lap, and at each lap every method only sees what was known at that
point. This makes runs reproducible and lets all methods be compared on exactly the same decisions.

## Simulator

**A simple, data-fitted tyre model.** Lap time is modelled from compound, tyre age, fuel burn and a per-driver pace
offset, fitted on the race's clean green-flag laps. We kept it simple on purpose: it is easy to explain, easy to
validate, and good enough to rank strategies. The pit-stop time loss is estimated from the race's own pit stops.

**Limits on stint length.** Without limits, the optimizer would happily run a tyre far longer than anyone did in
the race, trusting the model's extrapolation. We capped each compound's stint at a little more than the longest one
observed. The trade-off is that the caps partly reflect what teams chose to do.

**Traffic is not in the objective.** As in the proposal, the state includes gaps to nearby cars, but the objective
is only predicted race time. Modelling overtaking and traffic would have made the simulator much harder to build
and validate, so we list it as a limitation.

## Comparing the methods fairly

**The agent does not get the optimizer.** If the agent could call the optimizer, it would just copy the answer. Its
tools only simulate or compare strategies it picks itself, so the evaluation tests how well the LLM searches and
interprets the numbers. Giving it the optimizer is run separately as an ablation.

**The direct LLM sees the same numbers.** The no-tool LLM receives the same tyre-model summary as the agent, so the
gap between them reflects the value of the tool, not extra information. A version without those numbers is run as
an ablation.

**An extra rule-of-thumb baseline.** We added a simple heuristic that was not in the proposal, as a sanity check on
how hard the task is. It turned out to beat both LLM methods, and we report that.

**Invalid answers count.** LLMs sometimes return plans that break the rules (e.g. a stint that is too long). Instead
of dropping those decisions, which would flatter a method that often fails, we score them with a time penalty and
report how often it happens.

**Closed-loop runs added.** Scoring each lap separately cannot show what happens when a method's own earlier
choices pile up, so we also let each method drive the car for the rest of the race.

## Running the models

**A local open-weight model instead of a cloud API.** We ran gpt-oss:20b locally with Ollama on a single GPU, at two
reasoning-effort levels. This kept the experiments free and independent of API access, at the cost of testing only
one model.

**Clearer tool errors.** In early runs the agent kept proposing invalid plans even after the simulator rejected
them. We made the tool explain *why* a plan was invalid, which helped the agent correct itself.
