# Amendments to plan v2

Each amendment is made before the notebook it affects is run, and is recorded here with its reason.

## Amendment 1 (before notebook 02): sizing of the history-length users
Plan v2 Section 7 sets the capacity of the 20 long-history users (220 to 239) by the capacity rule applied to those
users, and says nothing about their partition sizes. Those users are a different population (20 sessions against 4 to
6), so the reserves calibrated on users 20 to 119 do not transfer to them and no certificate is claimed there.
Notebook 02 sizes their partition descriptively on the 20 users themselves: C_T and k_T at the empirical maxima of
D_T and S_u, with k on the first rung of the ladder that leaves two untrusted slots. B9 and B10 share that C_T. The
quantity of interest in this ablation is the context cost of pinning against the reserved lane as the trusted store
grows, reported in reports/02_long_context_chars.csv next to the retention tables.
