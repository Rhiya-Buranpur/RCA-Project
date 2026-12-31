# Dataset

The app downloads the **Concrete Compressive Strength** dataset from the UCI
Machine Learning Repository:

<https://archive.ics.uci.edu/ml/machine-learning-databases/concrete/compressive/Concrete_Data.csv>

It contains 1,030 observations and the eight mix-design inputs listed below,
plus compressive strength in MPa. UCI's dataset page identifies the data as
having no known copyright restrictions; verify the current UCI record and
citation requirements before redistribution:
<https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength>.

| Column | Description |
|---|---|
| cement | Cement (kg/m³) |
| blast_furnace_slag | Blast furnace slag (kg/m³) |
| fly_ash | Fly ash (kg/m³) |
| water | Water (kg/m³) |
| superplasticizer | Superplasticizer (kg/m³) |
| coarse_aggregate | Coarse aggregate (kg/m³) |
| fine_aggregate | Fine aggregate (kg/m³) |
| age | Curing age (days) |
| concrete_compressive_strength | Concrete compressive strength (MPa) |

Classification grades are derived from strength: C20 (<30 MPa), C30
(30–<40), C40 (40–<50), C50 (50–<60), and C60+ (60 or greater). The C20 bin
also includes observations below 20 MPa so every source record belongs to one
of the five requested classes.
