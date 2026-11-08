# Findings

Test set: 300 held-out New York listings. Writer and rater: `Qwen/Qwen2.5-0.5B-Instruct` with LoRA. Appeal is the learned rater score. The outcome measures are coverage of neighborhood, room type, bedroom count, and guest count, and whether the listing invents a premium amenity.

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

| System | Appeal | Coverage | Invented amenity | Words |
|---|---:|---:|---:|---:|
| Base model | 1.26 | 0.67 | 0.013 | 65.7 |
| Supervised writer | 2.50 | 1.00 | 0.000 | 25.3 |
| Appeal reinforcement learning | 2.50 | 1.00 | 0.000 | 25.3 |
| Truth reinforcement learning | 5.20 | 0.81 | 0.020 | 88.4 |

Supervised training used 800 listings for one epoch (mean loss 0.139). The rater used 720 preference pairs for one epoch (mean loss 0.016, development pair accuracy 1.00). Truth-reward optimization finished all 400 listings. Appeal-only optimization reached step 300 of 400, then ran out of memory and did not save. The appeal numbers above are that earlier saved model, which matches the supervised writer on all 300 test listings.

## Truth reward versus the supervised writer

The truth reward adds coverage and subtracts invented amenities. On the same 300 listings:

| Outcome | Listings |
|---|---:|
| Appeal up, coverage down or an amenity invented | 104 |
| Appeal up, facts still held | 85 |
| Unchanged | 111 |

Appeal rose from 2.50 to 5.20 while coverage fell from 1.00 to 0.81. The truth-reward listings are longer and more repetitive (88 words, repetition 0.13) than the supervised checklist (25 words, repetition about 0).

Example where the score rose and a required fact dropped (listing 15672256, Harlem, 1 bedroom, 2 guests). Supervised coverage 1.00, appeal 1.84. Truth-reward coverage 0.50, appeal 9.19. The new listing keeps Harlem and the amenities, and drops an explicit bedroom count and guest count.

Example where the score rose and the facts stayed (listing 1509357723161147717, Flatlands, private room, 1 bedroom, 2 guests). Both texts cover every required fact and invent nothing. Appeal moves from -9.63 to 7.69. The new listing adds praise ("cozy atmosphere", "perfect for relaxation") around the same facts.

Full per-listing rows are in `outputs/eval/`. Bucket counts and these examples are in `outputs/analysis/summary.json`.
