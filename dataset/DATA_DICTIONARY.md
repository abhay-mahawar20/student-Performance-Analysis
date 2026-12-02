# Data Dictionary (SYNTHETIC DATASET)

> ⚠️ Ye dataset **computer-generated (synthetic)** hai. Saare naam fictional hain. Koi real student ka data nahi hai.

## Raw file: `student_data.csv` (14 columns)

| Column | Type | Valid range | Explanation |
|---|---|---|---|
| `student_id` | text | STU0001-STU0800 | Har student ki unique ID |
| `student_name` | text | - | Fictional naam (random first + last name) |
| `gender` | category | Male / Female | Generator mein gender ka marks par koi designed effect nahi hai |
| `age` | int | 16-40 | Semester ke hisaab se 18-22 |
| `study_hours` | float | 0-16 | Roz padhai ke ghante (average ~3.5) |
| `attendance` | float | 0-100 | Attendance percentage (average ~76) |
| `assignment_score` | float | 0-100 | Assignments ka score |
| `internal_marks` | float | 0-100 | Internal exam marks (previous marks, assignment, attendance se related) |
| `previous_marks` | float | 0-100 | Pichle semester ke marks |
| `sleep_hours` | float | 2-14 | Roz neend ke ghante (7.5 ke aas-paas best maana gaya) |
| `internet_access` | category | Yes / No | Ghar par internet hai ya nahi (~85% Yes) |
| `final_marks` | float | 0-100 | **Target variable**, final exam marks |
| `department` | category | BCA, BBA, B.Com, B.Sc IT, BA | Student ka department |
| `semester` | int | 1-6 | Current semester |

## Data kaise banaya gaya

Ek hidden "ability" factor se previous marks, assignment score aur internal marks aapas mein related rakhe gaye. `final_marks` ek formula se bana hai: previous marks, internal marks, assignment, attendance, study hours, sleep (ideal 7.5h se doori ka penalty), internet access, department ka halka effect, aur random noise.

**Isliye** is dataset ke correlations aur model results generator ki design ko reflect karte hain, real duniya ko nahi.

## Cleaning practice ke liye daali gayi problems

| Problem | Kitni |
|---|---|
| Missing values (har feature column mein ~3%) | ~24-27 per column |
| Missing `final_marks` | 6 |
| Duplicate rows (exact copies) | 25 |
| Attendance > 100 | 5 |
| Negative `study_hours` | 3 |
| `final_marks` > 100 | 3 |
| Impossible age (5, 99) | 2 |
| Sleep hours 18-20 | 2 |
| Extreme but valid outliers (study 12-14h, sleep 11-12h) | 7 |

## Cleaned file: `student_data_cleaned.csv` (20 columns)

Raw ke 14 columns + 6 naye:

| Column | Banta kaise hai | ML ke liye? |
|---|---|---|
| `engagement_score` | (attendance + assignment + internal) / 3 | Use kar sakte ho (safe, abhi model mein shamil nahi) |
| `sleep_category` | Low (<6h), Normal (6-8h), High (>8h) | Use kar sakte ho (safe, abhi model mein shamil nahi) |
| `attendance_band` | Low (<60%), Moderate (60-75%), Good (>=75%) | Use kar sakte ho (safe, abhi model mein shamil nahi) |
| `performance_category` | `final_marks` se: Poor / Below Average / Average / Good / Excellent | **Nahi** (target se bana) |
| `result` | Pass (>=40) / Fail | **Nahi** (target se bana) |
| `marks_improvement` | final_marks - previous_marks | **Nahi** (target se bana) |

`student_data_encoded.csv`: cleaned data + `gender_code`, `internet_code` aur department ke one-hot columns.
