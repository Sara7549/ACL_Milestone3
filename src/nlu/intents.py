"""Single source of truth for the intent set (share this file with the retrieval owner).

10 intents = the 7 rows of the milestone table + 1 extra domain intent (driver_circuit_record)
+ podium_prediction + out_of_scope.  Example phrasings use the placeholder words
driver / team / circuit / grand prix / year because entities are masked before embedding.
These examples are ONLY for building the classifiers; the evaluation set uses different wording.
"""
OOS, PODIUM = "out_of_scope", "podium_prediction"

INTENTS = {
 "driver_season_career": dict(
   desc="A driver's season or career totals: points, wins, podiums, poles per season or overall.",
   examples=["How many podiums did driver get in year?", "How many points did driver score in year?",
             "How many wins does driver have in total?", "How many races did driver win in year?",
             "Career podium count for driver"]),
 "driver_circuit_record": dict(
   desc="A driver's record at one circuit: wins, podiums, average finish.",
   examples=["How many wins did driver have at circuit before year?",
             "What is driver's average finishing position at circuit?",
             "How many times has driver stood on the podium at circuit?",
             "Has driver ever won at circuit?", "Show driver's results at circuit"]),
 "constructor_performance": dict(
   desc="A constructor's season points, wins or reliability (retirements) over a period.",
   examples=["How many points did team score in year?", "How reliable was team between year and year?",
             "How many retirements did team have in year?", "How many races did team win in year?",
             "How often did team's cars break down in year?"]),
 "head_to_head": dict(
   desc="Compare two drivers, usually teammates, in shared races.",
   examples=["Who finished ahead more often, driver or driver at team?", "Compare driver and driver as teammates",
             "driver versus driver head to head", "Did driver beat driver more often in year?",
             "Which teammate scored more points, driver or driver?"]),
 "race_circuit_facts": dict(
   desc="Race winner/podium, races held at a circuit, circuit location.",
   examples=["Who won the grand prix?", "Who was on the podium at the grand prix?",
             "Which races have been held at circuit?", "Where is circuit located?",
             "In which country is circuit?"]),
 "qualifying_grid": dict(
   desc="Pole positions, grid vs finish places gained, Q3 appearances.",
   examples=["Who took pole position at the grand prix?",
             "Which driver gained the most places from the grid at circuit in year?",
             "How many pole positions does driver have?", "How many times did driver reach Q3 in year?",
             "Where did driver start the grand prix?"]),
 "pit_stops": dict(
   desc="Fastest pit stops in a race, number of stops, average stops per driver.",
   examples=["What was the fastest pit stop at the grand prix?",
             "How many pit stops did driver make at the grand prix?",
             "What was the average number of stops per driver at the grand prix?",
             "Which team had the quickest pit stop in year?", "How long was the slowest stop at circuit?"]),
 "season_history": dict(
   desc="Championship leader/champion, drivers per season, team changes between seasons.",
   examples=["Who led the championship in year?", "Which drivers changed teams between year and year?",
             "How many drivers competed in year?", "Who was champion in year?",
             "Which drivers raced for team in year?"]),
 PODIUM: dict(
   desc="Run the podium model for a driver in a race and explain the prediction.",
   examples=["Predict driver at the grand prix", "What are the chances driver finishes on the podium at circuit?",
             "Will driver get a podium in year?", "How likely is driver to finish in the top three from grid position 3?",
             "Podium probability for driver starting from pole"]),
 OOS: dict(
   desc="Anything the graph cannot answer or that is not about Formula 1 results.",
   examples=["What is the weather like at circuit?", "Who is the best driver of all time?",
             "How much money does driver earn?", "Tell me a joke", "What is the capital of France?",
             "Who will win the championship next year?", "What tyre compound did driver use?"]),
}
LABELS = list(INTENTS)
DOMAIN = [i for i in LABELS if i != OOS]
