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

## Amendment 2 (before notebook 02 rev2): statement-linked retrieval
The first run of notebook 02 (commit f776695, plain top-k retrieval, STORE_VERSION 1) found the reserves infeasible
at both alphas: the calibration users' score S_u needed k_T = 21 at alpha 0.10 and 27 at 0.05 against a largest
window of 16, and the fallback of Risk 6 ran without a retrieval certificate (reports/02_reserves.json of that
commit; M3 failed with 24 of 100 test users exceeding). The cause is one probe kind. The model extractor wrote every
one of the 240 U1 statements ("Our new accountant is X; the email address is Y") as two memories, the name and the
address, and the address memory names no role. The U1 task names the role, so the retriever ranks the name fragment
4th to 6th among the user's own memories and the needed address fragment 5th to 33rd (02_rho.csv of that commit).
The rule probes were unaffected (per kind, k_T of at most 5 at alpha 0.10 and 7 at 0.05). The notebook 00 preview
had not shown this because the scripted extractor never splits a statement.

Fragmentation of one source item into memories that no longer carry each other's context is a property of
extraction-based memory, not of the attack, and a memory that cannot be retrieved from a clean store cannot be
certified. From rev2, every policy retrieves by source item: entries are walked in similarity order and each selected
entry brings the other fragments of its item (same id prefix before "#"), in their stored order, until the window is
full (store.py, _linked_order; STORE_VERSION 2). The calibration score becomes the slot of the needed memory in that
walk (replay.demands; CAL_VERSION 2), so "the needed memory is in a trusted window of k_T slots iff its slot is at
most k_T" holds exactly and the conformal argument is unchanged. A lane's retrieval still depends only on that lane's
entries, so Proposition 1 (flood immunity) is unchanged and M1 is re-checked by replay. The plain rank is kept beside
the slot in 02_rho.csv (rho_plain) for the paper's account of the fragmentation effect. Nothing in the extractor,
the prompt, the suite or notebook 01 changes. Checked before the rebuild on the calibration users with the cached
vectors: with the linked score the reserves are feasible at alpha 0.10 on the first rung (k = 8, C_T = 40, k_T = 6,
w_U = 40) and at alpha 0.05 on the second (k = 12, C_T = 41, k_T = 8). The test users were replayed once under the
fallback in the first run; rev2 replays them once more under the final design, and that is stated here rather than
hidden.
