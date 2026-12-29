# Secondary checks

The primary method and evaluation plan remain fixed. The following additional checks were selected using development results before either full correction was scored on held data. They measure how much the headline comparison depends on the level of correction and the definition of a jump.

**Half strength.** Divide the encoded velocity coefficients by two and round to the nearest integer, with ties to even. Apply the same solver for the flow, then the same benchmark. This does not generally halve every final displacement. The check uses the two fixed full fits with no second round of fitting. Report all primary results regardless of which strength performs better. No optimisation of strength on the held data.

**Jump thresholds.** Count steps above 0.30, 0.40, 0.50, 0.60, 0.75 and 1.00 turns among edges where both endpoints are scored by both models. At each cut report the counts of events in both, either and neither model. Also give the original per-arm jump rate with its own scoring mask.

**Why these checks matter.** A geometry correction can move a point closer to the centre of a sheet but farther from a labelled fibre. In a development ablation without the training-anchor term, the rate of misses on those training anchors rose from about 2.5% to 7.9%. These anchors had influenced the reference model. They are not independent validation data. Reinstating the training term strongly reduced this effect. The held absolute test is essential. A result just below half a turn can still represent a large change along a line.
