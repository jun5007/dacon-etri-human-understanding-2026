# Competition retrospective

## 1. Initial approach

Because the Public Leaderboard rank affected the course grade, the initial objective was
to improve the Public score. After multiple model and preprocessing experiments, the
submission reached Public 1st. Validation and model choices were then adjusted with
Private generalization in mind; the Public rank moved to 3rd and 5th during that process,
and a later candidate returned to Public 1st. The surviving records do not conclusively
identify the exact final submission artifact.

## 2. What worked and what did not

Public 1st met the initial course objective. The Final Private result was 118th, showing
that the Public performance did not generalize to the full test distribution. The
remaining artifacts do not prove a single cause. Repeated Public-based selection and a
local validation scheme that did not represent the Private distribution are plausible
possibilities.

## 3. What I learned

Public rank and generalization are different evaluation criteria. Model selection,
validation design, and final-submission rules can matter as much as the model itself.
Experiments should be judged from predefined local validation and recorded evidence, not
from each leaderboard update.

## 4. What I will change

For future competitions I will record:

- local validation by model, fold, and random seed;
- Local–Public score differences;
- feature/model changes and the reason for each submission;
- probability distributions and calibration;
- the predefined rule used to choose the final submission.

The goal is to carry each failure analysis into the next competition instead of recording
rank alone.
