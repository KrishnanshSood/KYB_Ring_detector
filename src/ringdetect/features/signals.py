"""Signals as pure functions, each returning a score and evidence.

Not implemented yet: milestone 4.

Design note for name_theme (from the milestone 2 review): theme words such as
LONDON, WINDSOR, THAMES, AVON and MERCURY are common in ordinary UK company names,
so raw presence of a theme word means little. Score a cluster's theme as LIFT over
the pool's base rate for that theme:

    lift = (share of cluster names hitting theme T) / (share of pool names hitting T)

and only fire when the cluster has at least k hits and the lift clears a threshold,
damped for small clusters (a few hits in a small cluster can be chance). Report the
base rate in the evidence string, e.g. "6 of 7 names are landmarks (pool base rate
0.4%, lift 214x)". Base rates come from the pool being scored, never from labels.
Calibrate the threshold and damping on real Companies House data in milestone 6.
The same lift logic applies to name templates ("<X> HOLDINGS"), which are common too.
"""
