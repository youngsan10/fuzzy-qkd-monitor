| group | windows | static11 | static7 | fuzzy | bayes |
|---|---|---|---|---|---|
| clean (all) | 8800 | 0.0 % | 0.1 % | 1.6 % | 0.0 % |
| clean + fog only | 1200 | 0.0 % | 0.7 % | 11.8 % | 0.0 % |
| partial f=0.12/0.20 | 1000 | 0.0 % | 1.2 % | 98.8 % | 10.2 % |
| full intercept | 300 | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| slow ramp (0->0.4) | 1900 | 4.5 % | 45.9 % | 32.6 % | 49.4 % |

Ramp attack: attacked fraction f at the first alert (median over 20 seeds; lower = earlier)

| detector | median f at first alert | seeds with NO alert in ramp |
|---|---|---|
| static11 | 0.37 | 0/20 |
| static7 | 0.22 | 0/20 |
| fuzzy | 0.16 | 0/20 |
| bayes | 0.21 | 0/20 |
