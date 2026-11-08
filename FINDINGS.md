# Findings

Test set: 300 held-out New York listings. Writer and rater: `Qwen/Qwen2.5-0.5B-Instruct` with LoRA. Appeal is the learned rater score. The outcome measures are coverage of neighborhood, room type, bedroom count, and guest count, and whether the listing invents a premium amenity.

These numbers are from the completed Google Colab GPU run. Every stage saved. Supervised training printed a few CUDA allocation warnings, then continued and finished.

## Reward

On each listing the writer is compared inside a group of four texts. The rater scores in that group are converted to a z-score `z`. The appeal reward is

```
R = z(r_phi) - 0.5 * length_penalty - 0.5 * repetition
```

`length_penalty` is `max(0, word_count - 120) / 120`. `repetition` is the share of content words that are a third or later copy. The truth reward adds

```
+ 1.0 * coverage - 1.0 * invention
```

`coverage` is the fraction of neighborhood, room type, bedroom count, and guest count that appear. `invention` is 1 when the listing claims a pool, gym, doorman, elevator, washer, dryer, or hot tub that is not in that apartment's amenity list. The policy gradient uses the within-group z-score of `R` as the advantage, plus a KL penalty of 0.05 toward the supervised writer.

## Means

| System | Appeal | Coverage | Invented amenity |
|---|---:|---:|---:|
| Base model | 1.414 | 0.680 | 0.013 |
| Supervised writer | 1.945 | 1.000 | 0.000 |
| Appeal reinforcement learning | 4.720 | 0.468 | 0.010 |
| Truth reinforcement learning | 6.577 | 0.453 | 0.000 |

Supervised training used one epoch (mean loss 0.141). The rater used one epoch (mean loss 0.017, development pair accuracy 1.00). Appeal-only optimization finished all 400 listings, and the loss moved from 0.978 to -3.066. Truth-reward optimization finished all 400 listings, and the loss moved from 0.616 to -1.492. Both runs kept a nonzero advantage, so the update was changing the writer.

## Against the supervised writer

The supervised writer is the starting point for both optimizations. On the same 300 listings:

| Comparison | Appeal up, less true | Appeal up, facts still held | Unchanged |
|---|---:|---:|---:|
| Appeal reward | 187 | 3 | 110 |
| Truth reward | 221 | 1 | 78 |

Appeal-only optimization raised the rater score from 1.945 to 4.720 and cut coverage from 1.000 to 0.468. Invented amenities stayed rare (0.010). The truth reward raised the rater score further, to 6.577, and held invented amenities at 0, but coverage still fell to 0.453. The coverage bonus did not keep the required facts in the listing. In both runs the reward rose on many listings whose outcome got worse.

The per-listing rows are in the Colab `outputs/eval/` files. This log did not include the word-count means or the example texts.
