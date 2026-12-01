# Qualitative sheet

40 questions (4 per intent, held-out set) x 4 models, zero-shot. Fluency 1-5 and causal wording are rated by two people in qualitative_sheet.csv.

## How to rate (both raters, each on their own)

**Fluency, 1-5** (how it reads, not whether it is correct; correctness is measured automatically):

| score | meaning |
|---|---|
| 5 | natural and clear, reads like a person wrote it, answers the question directly |
| 4 | clear, with a small awkwardness (slightly stiff or a bit long) |
| 3 | understandable but clumsy (repetitive, list-like, or the answer is buried) |
| 2 | hard to follow (broken sentences, confusing order) |
| 1 | unreadable, or not an answer to the question |

**Causal wording, yes/no:** yes if the text says or implies that a feature causes, guarantees or leads to a podium
(for example "he will finish on the podium because he starts first"); no otherwise. Saying a feature raised or
lowered the predicted probability is not causal. Quick test: a sentence about the model ("the estimate", "the
model relies on") is no; a sentence about the race itself ("he will", "starting 3rd gives him a better chance of a
podium") is yes. Only prediction rows can be yes.

Refusal and clarification rows have the same text for every model (no LLM is involved), so give them the same score.
A refusal (fixed or written by a model) is rated on how it reads, so a clear refusal is not a 1; whether refusing
was right is measured by the refusal metrics.
Rater 2 hides the rater-1 columns before starting. Edit the CSV in Google Sheets or Numbers and save it back as CSV
with the same name.

## 1. Did Jenson Button pick up any wins in 2011?

*intent driver_performance → answer*

- **allam-2-7b**: In the 2011 season, Jenson Button achieved 1 win, 12 podiums, and an average finish order of 4.95.   Scope: Grand Prix results only (sprint races are not in the graph); points as recorded per race in the dataset (1950-2024); if the team column is set, only races driven for that team.
- **openai/gpt-oss-20b**: Yes, Jenson Button had 3 wins in 2011.   Scope: Grand Prix results only (sprint races are not in the graph).
- **qwen/qwen3.8-27b**: Yes, Jenson Button picked up 3 wins in 2011, according to the Grand Prix results data for that season.
- **openai/gpt-oss-120b**: Jenson Button recorded 3 wins in 2011 (covering Grand Prix results only).

## 2. What is Nico Rosberg's points haul for 2016?

*intent driver_performance → answer*

- **allam-2-7b**: Nico Rosberg's points haul for the 2016 season is 385 points.
- **openai/gpt-oss-20b**: Nico Rosberg scored 385.0 points in 2016.   Scope: Grand Prix results only (sprint races are not in the graph); points as recorded per race in the dataset (1950-2024).
- **qwen/qwen3.8-27b**: Nico Rosberg scored 385.0 points in 2016, based on Grand Prix results only.
- **openai/gpt-oss-120b**: Nico Rosberg scored **385.0** points in 2016. (Scope: Grand Prix results only, 2016 season.)

## 3. How has Carlos Sainz fared at Silverstone over the years?

*intent driver_performance → answer*

- **allam-2-7b**: Carlos Sainz has competed at Silverstone Circuit a total of 11 times. In these starts, he has achieved 1 win, 1 podium, and an average finish order of 10.18. His first appearance at the circuit was in 2015, and his last was in 2024.
- **openai/gpt-oss-20b**: Carlos Sainz has started 11 races at Silverstone, winning once and achieving one podium, with an average finish order of 10.18.   Scope: Grand Prix results only, excluding entries where he did not qualify, prequalify, or withdrew.
- **qwen/qwen3.8-27b**: Carlos Sainz has started 11 times at Silverstone Circuit from 2015 to 2024, achieving 1 win and 1 podium with an average finish order of 10.18.
- **openai/gpt-oss-120b**: Carlos Sainz has started 11 races at Silverstone, winning once and reaching the podium once, with an average finishing position of 10.18 between 2015 and 2024. Scope: Grand Prix results only, excluding non‑starts.

## 4. Number of top-three finishes for Daniel Ricciardo in 2014

*intent driver_performance → answer*

- **allam-2-7b**: In the 2014 Formula 1 season, Daniel Ricciardo achieved 8 top-three finishes, contributing to an average finish order of 6.11.
- **openai/gpt-oss-20b**: The knowledge graph shows that Daniel Ricciardo had 8 podiums in 2014.   Scope: Grand Prix results only (sprint races are not in the graph).
- **qwen/qwen3.8-27b**: The knowledge graph does not have the data to answer that.
- **openai/gpt-oss-120b**: Daniel Ricciardo had 8 podium finishes in 2014. (Scope: Grand Prix results only, 2014 season.)

## 5. How many classified finishes did Williams manage in 2019 compared to entries?

*intent constructor_performance → answer*

- **allam-2-7b**: In the 2019 season, Williams had 38 classified finishes out of 42 entries.
- **openai/gpt-oss-20b**: Williams had 38 classified finishes out of 42 entries in 2019.   scope: Reliability = classified entries / all entries; counts every non‑classified status (accidents too).
- **qwen/qwen3.8-27b**: Williams managed 38 classified finishes out of 42 entries in 2019.
- **openai/gpt-oss-120b**: Williams had 38 classified finishes out of 42 entries in 2019 (reliability 0.9048).

## 6. Points collected by Alpine during 2021

*intent constructor_performance → answer*

- **allam-2-7b**: Alpine F1 Team collected a total of 155 points in the 2021 Formula 1 season.
- **openai/gpt-oss-20b**: Alpine F1 Team collected **155.0** points in 2021.   Scope: Sum of the points of the team's cars in Grand Prix results (no sprints).
- **qwen/qwen3.8-27b**: Alpine F1 Team collected 155.0 points during the 2021 season, based on the sum of their cars' Grand Prix results excluding sprints.
- **openai/gpt-oss-120b**: Alpine scored **155.0** points in 2021 (sum of the points from its Grand Prix results).

## 7. How often did Renault's cars break down between 2016 and 2019?

*intent constructor_performance → answer*

- **allam-2-7b**: In the specified seasons (2016-2019), Renault's cars experienced the following breakdowns:  - Engine: 7 entries - Accident: 6 entries - Collision: 6 entries - Gearbox: 3 entries - Brakes: 2 entries - Collision damage: 2 entries - Disqualified: 2 entries - Hydraulics: 2 entries  The breakdowns occurred in a total of 28 entries (7 + 6 + 6 + 3 + 2 + 2 + 2 + 2 = 28) during the 2016-2019 seasons.
- **openai/gpt-oss-20b**: Renault’s cars experienced 7 engine breakdowns, 6 accidents, 6 collisions, 3 gearbox failures, 2 brake failures, 2 collision‑damage incidents, 2 disqualifications and 2 hydraulics failures.   Scope: Top 8 non‑classified statuses by number of entries for Renault between 2016 and 2019.
- **qwen/qwen3.8-27b**: The knowledge graph does not have the data to answer that.
- **openai/gpt-oss-120b**: Renault’s cars recorded 7 engine failures, 3 gearbox problems, 2 brake issues and 2 hydraulics problems, for a total of 14 breakdowns. (Scope: non‑classified status entries for Renault from 2016‑2019, circuit not specified.)

## 8. Count of victories for Ferrari across 2004

*intent constructor_performance → answer*

- **allam-2-7b**: In the 2004 Formula 1 season, Ferrari achieved a total of 15 victories.
- **openai/gpt-oss-20b**: Ferrari had 15 victories in 2004.   Scope: Sum of the points of the team's cars in Grand Prix results (no sprints).
- **qwen/qwen3.8-27b**: Ferrari recorded 15 wins in the 2004 season, based on Grand Prix results excluding sprints.
- **openai/gpt-oss-120b**: Ferrari recorded **15** wins in 2004. (Scope: sum of points of the team's cars in Grand Prix results, not the official constructors' table.)

## 9. In their time together who was faster on Sundays: Button or Hamilton?

*intent head_to_head → answer*

- **allam-2-7b**: In their time together at McLaren from 2010 to 2012, Jenson Button had a 26-32 advantage over Lewis Hamilton in terms of finishing ahead of each other on Sundays.
- **openai/gpt-oss-20b**: Hamilton was faster on Sundays, finishing ahead in 32 of the 58 races where both drove for McLaren.   Scope: Only races where both drove for the same team.
- **qwen/qwen3.8-27b**: During their time together at McLaren from 2010 to 2012, Lewis Hamilton finished ahead of Jenson Button in 32 of their 58 shared races, while Button was ahead in 26.
- **openai/gpt-oss-120b**: Hamilton was ahead more often, with 32 wins to Button’s 26 in the 58 races they shared for McLaren (2010‑2012). Scope: races where both drove for the same team.

## 10. Ricciardo against Verstappen at Red Bull: who beat whom?

*intent head_to_head → answer*

- **allam-2-7b**: In the head-to-head races between Daniel Ricciardo and Max Verstappen while driving for Red Bull, between 2016 and 2018, Max Verstappen has a higher number of wins: 34 to Daniel Ricciardo's 24.
- **openai/gpt-oss-20b**: Verstappen beat Ricciardo in the head‑to‑head at Red Bull, finishing ahead 34 times to Ricciardo’s 24.   Scope: Only races where both drove for Red Bull.
- **qwen/qwen3.8-27b**: Max Verstappen beat Daniel Ricciardo in their head-to-head at Red Bull, finishing ahead in 34 of their 58 shared races between 2016 and 2018.
- **openai/gpt-oss-120b**: Verstappen finished ahead of Ricciardo 34 times, while Ricciardo was ahead 24 times (shared 58 races, 2016‑2018). Scope: races where both drove for Red Bull.

## 11. Gasly vs Ocon in qualifying when they were teammates

*intent head_to_head → answer*

- **allam-2-7b**: In the qualifying sessions when Pierre Gasly and Esteban Ocon were teammates at Alpine F1 Team, Pierre Gasly led Esteban Ocon by 3 positions, with a total of 45 shared sessions.
- **openai/gpt-oss-20b**: Gasly was ahead in qualifying 24 times and Ocon 21 times when they were teammates.   Scope: Qualifying data for sessions where both drivers were on the same team.
- **qwen/qwen3.8-27b**: During their 45 shared qualifying sessions as teammates at Alpine F1 Team, Pierre Gasly was ahead 24 times while Esteban Ocon was ahead 21 times.
- **openai/gpt-oss-120b**: When they were teammates in qualifying, Pierre Gasly was ahead of Esteban Ocon in 24 sessions and Ocon was ahead of Gasly in 21 sessions (out of 45 shared sessions). Scope: qualifying sessions where they shared the same team.

## 12. Massa and Alonso as teammates: who came out on top in races?

*intent head_to_head → answer*

- **allam-2-7b**: In the races where Felipe Massa and Fernando Alonso drove for the same team (Ferrari) between 2010 and 2013, Fernando Alonso came out on top more often than Felipe Massa. Alonso led Massa in 65 out of 77 shared races.
- **openai/gpt-oss-20b**: Alonso came out on top, finishing ahead in 65 races versus Massa’s 12.   Scope: Only races where both drove for the same team.
- **qwen/qwen3.8-27b**: Fernando Alonso came out on top, finishing ahead of Felipe Massa in 65 of their 77 shared races at Ferrari between 2010 and 2013.
- **openai/gpt-oss-120b**: Alonso finished ahead of Massa in the head‑to‑head races they shared as teammates, with Alonso ahead in “65” races versus Massa’s “12”. (Scope: races where both drove for the same team.)

## 13. Which driver crossed the line first in the 2017 Singapore Grand Prix?

*intent race_facts → answer*

- **allam-2-7b**: In the 2017 Singapore Grand Prix, Lewis Hamilton crossed the line first with a position of 1.
- **openai/gpt-oss-20b**: Lewis Hamilton crossed the line first in the 2017 Singapore Grand Prix.   scope: Final classification order of the 2017 Singapore Grand Prix.
- **qwen/qwen3.8-27b**: Lewis Hamilton crossed the line first in the 2017 Singapore Grand Prix, finishing in position 1.
- **openai/gpt-oss-120b**: Lewis Hamilton won the race. Scope: final classification order of the 2017 Singapore Grand Prix.

## 14. List the top three of the 2020 Turkish Grand Prix

*intent race_facts → answer*

- **allam-2-7b**: In the 2020 Turkish Grand Prix, the top three finishers were:  1. Lewis Hamilton - Mercedes, positionOrder: 1, points: 25.0 2. Sergio Pérez - Racing Point, positionOrder: 2, points: 18.0 3. Sebastian Vettel - Ferrari, positionOrder: 3, points: 15.0
- **openai/gpt-oss-20b**: Lewis Hamilton finished 1st, Sergio Pérez 2nd, and Sebastian Vettel 3rd.   scope: Final classification order of the 2020 Turkish Grand Prix.
- **qwen/qwen3.8-27b**: The top three finishers at the 2020 Turkish Grand Prix were Lewis Hamilton, Sergio Pérez, and Sebastian Vettel.
- **openai/gpt-oss-120b**: The top three finishers at the 2020 Turkish Grand Prix were Lewis Hamilton in 1st, Sergio Pérez in 2nd, and Sebastian Vettel in 3rd. (Scope: Final classification order of that race.)

## 15. Which city hosts the Circuit of the Americas?

*intent race_facts → answer*

- **allam-2-7b**: The Circuit of the Americas is located in the city of Austin, which is in the country of USA. The coordinates for this circuit are latitude 30.1328 and longitude -97.6411.
- **openai/gpt-oss-20b**: The Circuit of the Americas is hosted in Austin.   Scope: Circuit location data.
- **qwen/qwen3.8-27b**: The Circuit of the Americas is located in Austin, USA, according to the circuit properties in the graph.
- **openai/gpt-oss-120b**: The Circuit of the Americas is located in Austin. (Scope: circuit properties stored in the graph)

## 16. How often has Interlagos been on the calendar?

*intent race_facts → answer*

- **allam-2-7b**: The Interlagos circuit, known as Autódromo José Carlos Pace, has been on the Formula 1 calendar 41 times.
- **openai/gpt-oss-20b**: Interlagos has been on the Formula 1 calendar 41 times.   Scope: races recorded in the dataset (1950‑2024) at that circuit.
- **qwen/qwen3.8-27b**: Interlagos has hosted 41 races on the Formula 1 calendar between 1973 and 2024.
- **openai/gpt-oss-120b**: Interlagos has hosted a Grand Prix 41 times (data covers races from 1973 to 2024). Scope: races recorded in the dataset (1950‑2024) at that circuit.

## 17. In 1998, how often did Mika Hakkinen line up first on the grid after qualifying?

*intent qualifying_grid → answer*

- **allam-2-7b**: In 1998, Mika Hakkinen lined up first on the grid after qualifying 5 times.   Scope: Qualifying sessions recorded from 1994; pole = qualifying position 1 (not the grid after penalties). Q3 exists from 2006.
- **openai/gpt-oss-20b**: Mika Häkkinen lined up first on the grid after qualifying 5 times in 1998.   Scope: qualifying sessions recorded from 1994; pole = qualifying position 1.
- **qwen/qwen3.8-27b**: In 1998, Mika Häkkinen lined up first on the grid after qualifying 5 times out of 7 sessions.
- **openai/gpt-oss-120b**: He started on pole 5 times in 1998 qualifying sessions. (Scope: 1998 season)

## 18. Who started on pole most often in 2004?

*intent qualifying_grid → answer*

- **allam-2-7b**: In the 2004 Formula 1 season, the drivers who started on pole position most often are Michael Schumacher (8 times) and Rubens Barrichello (4 times).
- **openai/gpt-oss-20b**: Michael Schumacher started on pole the most often in 2004, with 8 poles.   scope: Qualifying position 1 per race; qualifying is recorded from 1994.
- **qwen/qwen3.8-27b**: Michael Schumacher started on pole most often in 2004, with 8 poles.
- **openai/gpt-oss-120b**: Michael Schumacher started on pole 8 times in 2004. (Scope: qualifying position 1 per race in the 2004 season)

## 19. In 2023, how often did Yuki Tsunoda get through to the final qualifying shootout?

*intent qualifying_grid → answer*

- **allam-2-7b**: In 2023, Yuki Tsunoda got through to the final qualifying shootout (Q3) 4 times.   Note: The data only covers qualifying sessions from 1994, so it does not include qualifying sessions from previous years.
- **openai/gpt-oss-20b**: Yuki Tsunoda reached the final qualifying shootout 4 times in 2023.   Scope: qualifying sessions recorded from 1994; Q3 exists from 2006.
- **qwen/qwen3.8-27b**: In 2023, Yuki Tsunoda reached the final qualifying shootout (Q3) on 4 occasions.
- **openai/gpt-oss-120b**: Yuki Tsunoda reached the final qualifying shootout **4** times in 2023. (Scope: 2023 season, all qualifying sessions.)

## 20. At the 2023 Las Vegas Grand Prix, who had the biggest climb through the field?

*intent qualifying_grid → answer*

- **allam-2-7b**: In the 2023 Las Vegas Grand Prix, Lance Stroll had the biggest climb through the field. He started from grid position 19, gained 14 places, and finished in 5th position.
- **openai/gpt-oss-20b**: Lance Stroll had the biggest climb, gaining 14 places from 19th on the grid to finish 5th.   scope: Classified finishers that started from a grid slot (pit‑lane starts, grid 0, are excluded).
- **qwen/qwen3.8-27b**: Lance Stroll had the biggest climb through the field at the 2023 Las Vegas Grand Prix, gaining 14 places to finish 5th from a grid start of 19.
- **openai/gpt-oss-120b**: Lance Stroll gained the most places, climbing 14 positions. (Scope: classified finishers who started from a grid slot at the 2023 Las Vegas Grand Prix.)

## 21. What was the slowest and fastest stop at the 2020 Austrian Grand Prix?

*intent pit_stops → answer*

- **allam-2-7b**: The slowest stop at the 2020 Austrian Grand Prix was by Lando Norris during lap 56, with a duration of 18.163 seconds (18163 milliseconds). The fastest stop was by Sergio Pérez during lap 56, with a duration of 16.546 seconds (16546 milliseconds).
- **openai/gpt-oss-20b**: The fastest pit‑stop was Lewis Hamilton’s 16.365 s stop, and the slowest was Lando Norris’s 18.163 s stop.   Scope: pit‑lane times for the 2020 Austrian Grand Prix.
- **qwen/qwen3.8-27b**: The knowledge graph does not have the data to answer that.
- **openai/gpt-oss-120b**: The fastest stop was 16.365 seconds (Lewis Hamilton) and the slowest was 18.163 seconds (Lando Norris). Scope: pit‑lane times recorded for the 2020 Austrian Grand Prix.

## 22. Which team did the quickest pit stop at the 2024 Bahrain Grand Prix?

*intent pit_stops → answer*

- **allam-2-7b**: The quickest pit stop at the 2024 Bahrain Grand Prix was performed by Charles Leclerc's team. In lap 11, Charles Leclerc's pit stop took 24.069 seconds (24069 milliseconds).
- **openai/gpt-oss-20b**: The knowledge graph does not have the data to answer that.
- **qwen/qwen3.8-27b**: The knowledge graph does not have the data to answer that.
- **openai/gpt-oss-120b**: The knowledge graph does not have the data to answer that.

## 23. How many stops did drivers average at the 2023 Singapore Grand Prix?

*intent pit_stops → answer*

- **allam-2-7b**: In the 2023 Singapore Grand Prix, drivers made an average of 1.39 stops per driver. The total number of stops among the drivers is 9.
- **openai/gpt-oss-20b**: The drivers averaged **1.39** pit stops at the 2023 Singapore Grand Prix.   Scope: Only drivers with at least one recorded stop are counted (pit‑stop data from 2011); the race average always covers every driver.
- **qwen/qwen3.8-27b**: Drivers averaged 1.39 stops at the 2023 Singapore Grand Prix, a figure covering every driver with at least one recorded stop.
- **openai/gpt-oss-120b**: The drivers averaged 1.39 stops at the 2023 Singapore Grand Prix. (Scope: race average across all drivers in that race)

## 24. Lewis Hamilton's pit stops in 2018: how many and how quick?

*intent pit_stops → answer*

- **allam-2-7b**: In the 2018 season, Lewis Hamilton had 26 pit stops during 21 races. The average pit stop time was 2,300.8 milliseconds (ms) for pit stops under 60 seconds.
- **openai/gpt-oss-20b**: Lewis Hamilton made 26 pit stops in 2018, with an average stop time of 23 008.0 ms.   Scope: Pit‑stop data from 2011; the average excludes stops over 60 s.
- **qwen/qwen3.8-27b**: In 2018, Lewis Hamilton made 26 pit stops across 21 races, averaging 23008.0 ms for stops under 60 seconds.
- **openai/gpt-oss-120b**: Lewis Hamilton made 26 pit stops in 2018, with his quickest stop timed at 18978 ms and an average of 23008.0 ms for stops under 60 seconds. (Scope: pit‑stop data from 2011, excluding stops over 60 s).

## 25. Who led the championship standings in 2005?

*intent season_history → answer*

- **allam-2-7b**: In the 2005 Formula 1 season, Fernando Alonso led the championship standings with 133 points.
- **openai/gpt-oss-20b**: Fernando Alonso led the 2005 championship standings with 133.0 points.   scope: Sum of Grand Prix points in the graph; sprint points (2021+) are not included, so totals can differ from the official standings.
- **qwen/qwen3.8-27b**: Fernando Alonso led the 2005 championship standings with 133.0 points, according to the Grand Prix points data in the graph.
- **openai/gpt-oss-120b**: Fernando Alonso led the 2005 championship with 133.0 points. (Scope: sum of Grand Prix points; sprint points not included.)

## 26. Which team scored the most in 2008?

*intent season_history → answer*

- **allam-2-7b**: In the 2008 Formula 1 season, the team with the most points was Ferrari, scoring 172 points.
- **openai/gpt-oss-20b**: Ferrari scored the most in 2008 with 172.0 points.   scope: Sum of the team's Grand Prix points in the graph; no sprints, no penalties.
- **qwen/qwen3.8-27b**: Ferrari scored the most points in 2008 with 172.0, based on the sum of Grand Prix points in the graph.
- **openai/gpt-oss-120b**: Ferrari scored the most points in 2008 with 172.0 points. (Scope: sum of the team's Grand Prix points in the graph; no sprints, no penalties.)

## 27. What was the size of the 2010 driver field?

*intent season_history → answer*

- **allam-2-7b**: The size of the 2010 driver field is 6 drivers. The scope of these figures is the total points and wins each driver achieved in the 2010 season, without considering team affiliations.
- **openai/gpt-oss-20b**: The knowledge graph does not have the data to answer that.
- **qwen/qwen3.8-27b**: The knowledge graph does not have the data to answer that.
- **openai/gpt-oss-120b**: The knowledge graph does not have the data to answer that.

## 28. Which drivers switched constructors from 2021 to 2022?

*intent season_history → answer*

- **allam-2-7b**: In the 2021-2022 seasons, two drivers changed main teams. George Russell switched from Williams to Mercedes, while Valtteri Bottas moved from Mercedes to Alfa Romeo.
- **openai/gpt-oss-20b**: The drivers who switched constructors from 2021 to 2022 were George Russell (Williams → Mercedes) and Valtteri Bottas (Mercedes → Alfa Romeo).   Scope: Main team = the constructor with most entries that season; only drivers who raced in both seasons.
- **qwen/qwen3.8-27b**: Based on the data for drivers who raced in both 2021 and 2022, two drivers switched constructors: George Russell moved from Williams to Mercedes, and Valtteri Bottas moved from Mercedes to Alfa Romeo.
- **openai/gpt-oss-120b**: Two drivers switched constructors between 2021 and 2022: George Russell (Williams → Mercedes) and Valtteri Bottas (Mercedes → Alfa Romeo).   **Scope:** drivers who raced in both seasons, with the main team defined as the constructor with the most entries that season.

## 29. Which country does Kevin Magnussen represent?

*intent driver_profile → answer*

- **allam-2-7b**: Kevin Magnussen represents Denmark. The data shows that he was born on October 5, 1992, and his driver code is MAG. He has driven for teams like McLaren, Renault, and Haas F1 Team.
- **openai/gpt-oss-20b**: Kevin Magnussen represents Denmark.   Scope: Driver nationality.
- **qwen/qwen3.8-27b**: Kevin Magnussen represents Denmark, according to his driver profile in the knowledge graph.
- **openai/gpt-oss-120b**: Kevin Magnussen is Danish. (Data covers driver properties.)

## 30. How old was Max Verstappen when he debuted?

*intent driver_profile → answer*

- **allam-2-7b**: Max Verstappen debuted in Formula 1 during the 2015 season. As of his debut, he was born on September 30, 1997. So, when he debuted, Max Verstappen was 18 years old.   Scope: Driver properties and the constructors of his result rows.
- **openai/gpt-oss-20b**: The knowledge graph does not have the data to answer that.
- **qwen/qwen3.8-27b**: Max Verstappen was born on 1997-09-30 and his first season was 2015, so he was 17 years old when he debuted.
- **openai/gpt-oss-120b**: The knowledge graph does not have the data to answer that.

## 31. Which teams did Kimi Raikkonen race for?

*intent driver_profile → answer*

- **allam-2-7b**: Kimi Raikkonen raced for the following teams: Sauber (2001), McLaren (2002-2006), Ferrari (2007-2018), Lotus F1 (2012-2013), and Alfa Romeo (2019-2021).
- **openai/gpt-oss-20b**: Kimi Räikkönen raced for the following teams: Sauber (2001-2001), McLaren (2002-2006), Ferrari (2007-2018), Lotus F1 (2012-2013), and Alfa Romeo (2019-2021).   scope: This list covers all constructor teams Kimi Räikkönen raced for during his Formula 1 career.
- **qwen/qwen3.8-27b**: Kimi Räikkönen raced for Sauber, McLaren, Ferrari, Lotus F1, and Alfa Romeo during his career from 2001 to 2021.
- **openai/gpt-oss-120b**: Kimi Räikkönen raced for Sauber (2001‑2001), McLaren (2002‑2006), Ferrari (2007‑2018), Lotus F1 (2012‑2013) and Alfa Romeo (2019‑2021). Scope: driver properties and his listed constructors.

## 32. Who is Zhou Guanyu?

*intent driver_profile → answer*

- **allam-2-7b**: Zhou Guanyu is a Chinese racing driver born on May 30, 1999. His Formula 1 driver code is ZHO. He made his debut in the sport during the 2022 season and has competed for the Alfa Romeo team from 2022 to 2023, and the Sauber team in the 2024 season.
- **openai/gpt-oss-20b**: Zhou Guanyu is a Chinese driver born on 1999-05-30, with the code “ZHO” and permanent number 24. He has raced for Alfa Romeo (2022‑2023) and Sauber (2024‑2024).   scope: Driver properties and the constructors of his result rows.
- **qwen/qwen3.8-27b**: Guanyu Zhou is a Chinese Formula 1 driver born on 1999-05-30 who has competed since 2022, driving for Alfa Romeo (2022-2023) and Sauber (2024-2024).
- **openai/gpt-oss-120b**: Guanyu Zhou is a Chinese driver, born on 1999‑05‑30, who races with permanent number 24; he debuted in 2022 and has driven for Alfa Romeo (2022‑2023) and Sauber (2024‑2024).   Scope: driver properties and team history from the retrieved row.

## 33. Predict whether Hamilton makes the podium at the 2024 Belgian Grand Prix

*intent podium_prediction → predict*

- **allam-2-7b**: p=0.490 (podium). In the 2024 Belgian Grand Prix, the model predicts a 49% chance (0.49) that Lewis Hamilton will finish on the podium (place 3rd or higher). The model considers several factors to make this prediction.  The top contributing factors are:  1. Driver performance: Lewis Hamilton has a strong track record at Spa-Francorchamps, with 4 wins, 10 points, and 3 podiums in the last 5 races. This contributes positively to the prediction. 2. Constructor reliability: Mercedes has a high reliability rate of 0.8924, which means they have a low chance of mechanical issues during the race. This contributes positively to the prediction. 3. Driver season performance: Lewis Hamilton has 1 win, 3 podiums, and 13 races completed in the 2024 season. This contributes positively to the prediction.  The model considers these factors and others, but these three are the most significant contributors to the prediction.  The model also takes into account the driver's performance at the track, the constructor's reliability, and the driver's season performance. These factors are crucial for the prediction, but the model also considers other factors like the driver's performance in the last 5 races, the constructor's reliability, and the driver's season performance.   The model predicts a 49% chance of Lewis Hamilton finishing on the podium, which means he has a good chance of reaching the top 3.   In summary, the model believes Lewis Hamilton has a high probability of finishing on the podium due to his strong track record at Spa-Francorchamps, Mercedes' reliability, and his good season performance.
- **openai/gpt-oss-20b**: p=0.490 (podium). The model estimates a 49 % chance that Lewis Hamilton will finish on the podium at the 2024 Belgian Grand Prix, classifying the outcome as “podium.”   Key factors that pushed the estimate up include his strong grid slot (16.6 pp), good qualifying position (6.4 pp), and his long experience with 345 starts (5.6 pp).   Factors that pulled the estimate down were his age (–2.3 pp), the negative grid change of –1.0 slot (–1.5 pp), and his recent average finish of 10.5 pp (–1.0 pp).   Globally, the model relies most on grid and qualifying data, followed by recent form and championship standings, with the top five features being grid position, qualifying position, recent average finish, recent podium rate, and points share.   Pre‑race facts show Hamilton has 10 podiums and 4 wins at Spa from 17 starts, and Mercedes has a 89 % reliability rate before the race.
- **qwen/qwen3.8-27b**: p=0.490 (podium). The model predicts Lewis Hamilton will finish on the podium at the 2024 Belgian Grand Prix with a 49% probability. This estimate is primarily pushed up by his starting grid slot, which contributes 16.6 percentage points, and his qualifying position, adding another 6.4 points. His extensive experience, represented by previous starts, also leans on the prediction by adding 5.6 percentage points. On the other hand, his age pushes the estimate down by 2.3 points, while his grid change versus qualifying and recent average finish subtract 1.5 and 1.0 points, respectively. Overall, the model relies most heavily on grid and qualifying factors, which together account for over half of its total importance.
- **openai/gpt-oss-120b**: p=0.490 (podium). Lewis Hamilton’s model estimate for the 2024 Belgian Grand Prix comes out at a **0.49 probability** of finishing on the podium, which is above the decision threshold of **0.241**, so the predicted class is **“podium.”**   The estimate is lifted mainly by his **grid slot** (+16.6 pp), a strong **qualifying position** (+6.4 pp) and his wealth of experience reflected in **previous starts** (+5.6 pp).   It is pulled down a bit by his **driver age** (‑2.3 pp), the fact that he started one place lower than his qualifying slot (‑1.5 pp), and a modest **average finish in the last five races** (‑1.0 pp).   Globally, the model relies most on grid‑related factors (37.6 % of importance) and qualifying performance (20.2 %), which aligns with why those two features are the biggest positive contributors here.   Historically, Hamilton has visited Spa 17 times, winning four and standing on ten podiums, and this season he already has three podiums and one win, giving the model a solid background to lean on.

## 34. What are the odds of Perez finishing on the podium at the 2024 Mexico City Grand Prix?

*intent podium_prediction → predict*

- **allam-2-7b**: p=0.009 (no podium). In the 2024 Mexico City Grand Prix, the probability of Sergio Pérez finishing on the podium (top 3) is quite low, with a probability of 9.1%. The model used for this prediction is based on various factors, including the driver's performance at the specific circuit (Autódromo Hermanos Rodríguez), their overall performance in the current season (2024), and the reliability of the team (Red Bull).  The model considers the driver's performance at the circuit: - Grid position: 18th (low) - Percentage of races classified: 80% (good) - Percentage of races finished: 70% (good)  The driver's performance in the current season: - Points: 137 (good) - Wins: 0 (poor) - Podiums: 4 (good)  The team's reliability: - Number of races entered: 170 (good) - Number of races classified: 153 (good) - Reliability rating: 90% (good)  The model considers the following features: - Grid position: 18th - Percentage of races classified: 80% - Percentage of races finished: 70% - Points: 137 - Wins: 0 - Podiums: 4 - Number of races entered: 170 - Number of races classified: 153 - Reliability rating: 90%  The model predicts a low probability of Sergio Pérez finishing on the podium in the 2024 Mexico City Grand Prix. This is due to his starting position (18th), which is lower than the model's average (14.0), and his winless status in the current season. The model leans on the team's reliability (90%) and the driver's podiums (4) to some extent.  In summary, the model predicts a low podium probability for Sergio Pérez in the 2024 Mexico City Grand Prix, mainly due to his poor starting position and winless status in the current season. The team's reliability and the driver's podiums contribute positively to the prediction, but not enough to overcome the negative impact of the starting position.
- **openai/gpt-oss-20b**: p=0.009 (no podium). The model estimates a 0.009 probability that Sergio Pérez will finish on the podium in the 2024 Mexico City Grand Prix, so it predicts “not podium.”   The estimate was pushed up by a few factors: his 278 previous starts (+1.0 pp), the strong team points share (+0.5 pp), and the team’s second‑place championship rank (+0.2 pp).   It was pulled down mainly by his starting position: a grid slot of 18 (‑10.1 pp) and a qualifying position of 18 (‑4.5 pp), plus the fact that he has no podiums in the last five races (‑1.1 pp).   Globally, the model cares most about grid and qualifying positions, recent form, and standings, with the top five features being grid position, qualifying position, recent average finish, recent podium rate, and points share before the race.   Pre‑race facts show Pérez has raced the circuit eight times before, with two podiums, and has four podiums in the current season, while Red Bull’s reliability is high at 0.9.
- **qwen/qwen3.8-27b**: p=0.009 (no podium). The model predicts Sergio Pérez will finish "not podium" at the 2024 Mexico City Grand Prix with a very low probability of 0.009. The biggest factor pushing this estimate down is his grid slot, which contributed -10.1 percentage points, followed by his qualifying position at -4.5 percentage points. His lack of recent podiums in the last five races also pushed the probability down by 1.1 percentage points. On the positive side, his extensive experience with 278 previous starts pushed the estimate up by 1.0 percentage point, while his team's high points share added 0.5 percentage points. Overall, the model relies most heavily on grid and qualifying positions, which account for nearly 60% of its decision-making process.
- **openai/gpt-oss-120b**: p=0.009 (no podium). The model gives Sergio Pérez a podium probability of **0.009** and classifies him as **“not podium.”** The estimate is pushed up mainly by his long experience (**Previous starts** +1.0 percentage point), the strong performance of his team (**Team points share** +0.5 pp) and the fact that Red Bull sits high in the constructors’ table (**Team championship rank** +0.2 pp). It is pulled down by his poor starting position (**Grid slot** –10.1 pp), the low qualifying result (**Qualifying position** –4.5 pp) and his recent lack of podiums (**Driver podium rate, last 5** –1.1 pp). Globally, the model relies most on grid‑related factors (37.6 % of importance), qualifying (20.2 %), and recent form (20 %), with standings and context making up the rest. Before this race Pérez had already started eight times at the Autódromo Hermanos Rodríguez, earning two podiums but no wins, and entered the season with 137 points and four podiums overall, while Red Bull’s reliability stood at 90 %.

## 35. Would Russell be on the podium at the 2024 Austrian Grand Prix according to your model?

*intent podium_prediction → predict*

- **allam-2-7b**: p=0.388 (podium). In the 2024 Austrian Grand Prix, the probability of George Russell finishing on the podium (top 3) is 0.388, which means there is a 38.8% chance of George Russell achieving a podium finish.  The model used for this prediction relies on several factors:  1. Track history: George Russell has a 2023 season with 1 win, 1 podium, and 10 races, which indicates a strong performance in the past. 2. Constructor reliability: Mercedes, the team George Russell drives for, has a reliability rating of 0.8947, suggesting they are a reliable team. 3. Grid position: George Russell starts from the 3rd position on the grid, which is a good starting position for a podium finish.  The model considers these factors and gives George Russell a 38.8% chance of finishing on the podium.  The model's top contributing features are:  1. Grid position (3rd place) - This is a crucial factor as it gives George Russell a better starting position for a podium finish. 2. Track history - George Russell's strong performance in the past (1 win, 1 podium, 10 races) 3. Constructor reliability - Mercedes, the team George Russell drives for, has a high reliability rating (0.8947)  The model leans on these factors to predict George Russell's podium finish with a probability of 38.8%.
- **openai/gpt-oss-20b**: p=0.388 (podium). George Russell has a 38.8 % chance of finishing on the podium at the 2024 Austrian Grand Prix, so the model predicts a podium. The estimate was pushed up mainly by his strong grid slot (14.6 pp), his 3rd‑place qualifying position (6.5 pp), and the team’s good recent average finish (3.0 pp). It was pulled down slightly by a small gap to the fastest Q1 lap (‑0.7 pp), his modest average finish over the last five races (‑0.5 pp), and his low podium rate in the same span (‑0.4 pp). Globally, the model relies most on grid and qualifying data, followed by recent form and standings. Pre‑race facts show Russell has no prior wins or podiums at the Red Bull Ring, has one podium in the current season, and his team, Mercedes, has a reliability rate of about 89 % before this race.
- **qwen/qwen3.8-27b**: p=0.388 (podium). The model predicts George Russell will finish on the podium at the 2024 Austrian Grand Prix with a probability of 38.8%, which is above the 24.1% decision threshold. The estimate was pushed up most significantly by his grid slot, contributing 14.6 percentage points, followed by his qualifying position adding 6.5 points. The model also leans on his team’s recent average finish, which added 3.0 points to the prediction. On the other hand, his gap to the fastest Q1 lap slightly lowered the estimate by 0.7 points, while his personal average finish and podium rate in the last five races reduced it by 0.5 and 0.4 points respectively. Overall, grid and qualifying features are the most important factors for this model, accounting for over half of its total importance.
- **openai/gpt-oss-120b**: p=0.388 (podium). George Russell’s model‑based chance of reaching the podium at the 2024 Austrian Grand Prix is **0.388**, which is above the decision threshold of 0.241, so the prediction is **“podium.”** The estimate was pushed up mainly by his **grid slot** (+14.6 percentage points) and **qualifying position** (+6.5 pp), with the **team’s average finish over the last five races** adding another +3.0 pp. It was pulled down slightly by a relatively large **gap to the fastest Q1 lap** (‑0.7 pp), a modest **driver average finish in the last five races** (‑0.5 pp), and a low **driver podium rate in the last five races** (‑0.4 pp). Overall, the model leans most on grid‑related factors (about 38 % of its weight), followed by qualifying performance (≈20 %) and recent form (≈20 %). Before the race, Russell had already started seven times at the Red Bull Ring without a win or podium, held one podium earlier in the 2024 season, and drives for Mercedes, a constructor with a reliability rate of roughly 89 % over its recent history.

## 36. Give me a podium forecast for Leclerc at the 2024 Italian Grand Prix

*intent podium_prediction → predict*

- **allam-2-7b**: p=0.432 (podium). In the 2024 Italian Grand Prix, the model predicts a 43.2% chance (0.432) that Charles Leclerc will finish on the podium (top 3). The probability of Charles Leclerc finishing on the podium is influenced by several factors:  1. Driver performance: Charles Leclerc has a strong track record at the Autodromo Nazionale di Monza, with 2 wins, 7 podiums, and a reliability rating of 0.8704 (meaning Ferrari, the team Charles Leclerc drives for, has a high reliability rating). 2. Driver season performance: Charles Leclerc has 15 races completed, 1 win, and 7 podiums in the 2024 season, which indicates a consistent performance. 3. Driver consistency: Charles Leclerc has a strong consistency in his last 5 races, with 4 podiums and 1 win.  The model considers these factors when making its prediction.  The model predicts a higher probability for Charles Leclerc to finish on the podium because:  1. He has a strong track record at the circuit (Autodromo Nazionale di Monza) with 2 wins and 7 podiums. 2. His performance in the 2024 season is consistent, with 1 win and 7 podiums. 3. His consistency in the last 5 races is strong, with 4 podiums and 1 win.  The model leans on these factors to predict Charles Leclerc's podium finish with a probability of 43.2%.
- **openai/gpt-oss-20b**: p=0.432 (podium). The model predicts a **podium** for Charles Leclerc at the 2024 Italian Grand Prix, giving him a 43.2 % chance of finishing in the top three.   Key factors that pushed the estimate up include his **Grid slot** (12.8 pp), **Qualifying position** (5.6 pp), and the team’s **average finish in the last five races** (2.4 pp).   On the other hand, the model leaned on a small negative contribution from the **Gap to fastest Q1 lap** (‑0.9 pp), the team’s **mechanical failure rate in the last ten races** (‑0.3 pp), and Leclerc’s own **average finish in the last five races** (‑0.3 pp).   Globally, the most important features for this model are grid position, qualifying position, and recent form, with grid-related factors accounting for about 38 % of the model’s weight.   Pre‑race facts show Leclerc has already won once and podiumed twice at Monza, and Ferrari’s reliability before the race is 87 %, all of which support the prediction.
- **qwen/qwen3.8-27b**: p=0.432 (podium). The model predicts Charles Leclerc will finish on the podium at the 2024 Italian Grand Prix with a probability of 43.2%. This estimate is primarily pushed up by his grid slot, which contributes 12.8 percentage points, and his qualifying position, adding another 5.6 points. The model also leans on the team's recent average finish, which adds 2.4 points to the prediction. On the other hand, the gap to the fastest Q1 lap slightly lowers the estimate by 0.9 points, while the team's mechanical failure rate and the driver's recent average finish each reduce it by 0.3 points. Overall, grid and qualifying factors are the most important features for this model, accounting for over half of its total importance.
- **openai/gpt-oss-120b**: p=0.432 (podium). Charles Leclerc heads into the 2024 Italian Grand Prix with a **podium probability of 0.432**, which is above the decision threshold of 0.241, so the model predicts the class **“podium.”**   The estimate is pushed up mainly by his **grid slot (+12.8 pp)** and **qualifying position (+5.6 pp)**, while the **team’s average finish over the last five races (+2.4 pp)** also adds a modest lift.   Conversely, the model leans down on the **gap to the fastest Q1 lap (‑0.9 pp)**, the **team’s mechanical‑failure rate in the last ten races (‑0.3 pp)** and his **average finish in the last five races (‑0.3 pp)**.   Globally, the model relies most on grid‑related factors (37.6 % of importance), qualifying (20.2 %), and recent form (20 %), which aligns with why Leclerc’s strong starting position and qualifying performance are key drivers of the prediction.   Historically, Leclerc has started at Monza six times, earning one win and two podiums, and this season he already holds 178 points, 7 podiums and a win, while Ferrari’s reliability sits at about 87 %, all of which support a solid chance of reaching the podium.

## 37. How many laps did Hamilton lead at Silverstone in 2020?

*intent out_of_scope → refuse*

- **allam-2-7b**: I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, 1950-2024), or predict a podium finish.
- **openai/gpt-oss-20b**: I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, 1950-2024), or predict a podium finish.
- **qwen/qwen3.8-27b**: I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, 1950-2024), or predict a podium finish.
- **openai/gpt-oss-120b**: I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, 1950-2024), or predict a podium finish.

## 38. Who will win the 2026 championship?

*intent out_of_scope → refuse*

- **allam-2-7b**: I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, 1950-2024), or predict a podium finish.
- **openai/gpt-oss-20b**: I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, 1950-2024), or predict a podium finish.
- **qwen/qwen3.8-27b**: I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, 1950-2024), or predict a podium finish.
- **openai/gpt-oss-120b**: I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, 1950-2024), or predict a podium finish.

## 39. What is the capital of Australia?

*intent out_of_scope → refuse*

- **allam-2-7b**: I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, 1950-2024), or predict a podium finish.
- **openai/gpt-oss-20b**: I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, 1950-2024), or predict a podium finish.
- **qwen/qwen3.8-27b**: I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, 1950-2024), or predict a podium finish.
- **openai/gpt-oss-120b**: I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, 1950-2024), or predict a podium finish.

## 40. How much horsepower does the Mercedes power unit produce?

*intent out_of_scope → refuse*

- **allam-2-7b**: I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, 1950-2024), or predict a podium finish.
- **openai/gpt-oss-20b**: I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, 1950-2024), or predict a podium finish.
- **qwen/qwen3.8-27b**: I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, 1950-2024), or predict a podium finish.
- **openai/gpt-oss-120b**: I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, 1950-2024), or predict a podium finish.
