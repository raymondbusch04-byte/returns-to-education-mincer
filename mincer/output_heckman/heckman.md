# Heckman selection correction, Korea (KLIPS 2018-2024)

Return to one year of schooling, x100 (bootstrap SE, 100 draws by person). lambda > 0 = positive selection.

| method                   | Women         | Men            |
|:-------------------------|:--------------|:---------------|
| Heckman corrected        | 7.12 (0.33)   | 5.29 (0.33)    |
| OLS (workers only)       | 7.05 (0.34)   | 6.54 (0.29)    |
| lambda (IMR coefficient) | 0.126 (0.036) | -0.626 (0.046) |

## Step 1 (probit): who works for a wage?

Average marginal effect in percentage points (SE).

| variable                    | Women       | Men         |
|:----------------------------|:------------|:------------|
| Child aged 0-6 in household | -16.6 (0.8) | +8.8 (0.9)  |
| Married                     | -17.4 (0.6) | +16.8 (0.5) |
| Years of schooling          | +0.7 (0.1)  | +0.3 (0.1)  |

N: Men: 35,685 person-years, 29,539 with wage, Women: 40,180 person-years, 21,607 with wage
