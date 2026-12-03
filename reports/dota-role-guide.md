# Dota 2 role vocabulary for LastPick

Research date: 2026-11-27. This is a product/research guide, not a change to the shipped recommender. Repository constraints come from `AGENTS.md`. External evidence is linked beside the claims it supports; proposed terminology and design decisions are identified as recommendations.

## Four different meanings of “role”

LastPick should keep hero capabilities, resource position, lane, and draft function separate. A hero can fill several functions while occupying one intended resource position. A lane observation is evidence about an assignment, not the assignment itself. Research on Dota role identification explicitly separates movement, resource priority, and ability priorities, and warns that performance-based measurements can confound role identification. That paper supports the distinction, not the accuracy of LastPick's heuristics. [Demediuk et al., AIIDE 2019](https://cdn.aaai.org/ojs/5235/5235-52-8333-1-10-20190920.pdf)

| Dimension | Meaning | Example of useful wording | What it does not establish |
| --- | --- | --- | --- |
| Valve descriptor | A broad hero capability label | “Carry / Disabler / Initiator capabilities” | Which player receives farm in this match |
| Resource position | Intended allocation of team resources, conventionally positions 1–5 | “Position 1: primary farming core” | Highest final net worth, damage, or kills |
| Lane | An opening map assignment or measured early location | “Intended safelane”; “observed early safelane” | A unique position or permanent location |
| Draft function | What the lineup asks a hero to supply | “Initiation, sustained damage, save, tower pressure” | A single exclusive class or proven match outcome |

The position vocabulary recommended here is: **1 primary farming core; 2 second core, commonly mid; 3 third core, commonly offlane; 4 support; 5 hard support.** The numbers express a team plan rather than a compulsory final wealth ordering. “Commonly” is essential: dual lanes, lane swaps, roaming, and resource transfers break a fixed lane-to-position mapping. Use “carry” only with context: a Valve capability label, intended position 1, or post-match inferred position 1 are different statements. This operational convention follows the paper's resource-allocation framing; it is not a Valve-enforced five-class taxonomy. [AIIDE role-identification study](https://cdn.aaai.org/ojs/5235/5235-52-8333-1-10-20190920.pdf)

## Valve descriptors and a practical function vocabulary

Valve hero pages expose a role scale containing Carry, Support, Nuker, Disabler, Jungler, Durable, Escape, Pusher, and Initiator. **Text extraction prints the whole scale**, so the appearance of a word on an extracted page does not prove that a particular hero has a positive rating for it. Preserve authoritative structured values or inspect the displayed rating before assigning tags. These labels are not five farm positions. [Valve's Faceless Void page](https://www.dota2.com/hero/facelessvoid)

For LastPick explanations, the following are recommended plain-language interpretations, not quoted Valve definitions:

| Descriptor | Useful interpretation | Qualification needed |
| --- | --- | --- |
| Carry | Potential to convert resources into later combat impact | Not an automatic position-1 assignment |
| Support | Tools that enable or protect allies | Does not fix position 4 versus 5 |
| Nuker | Burst spell damage | Different from sustained damage |
| Disabler | Restricts enemy actions | Specify stun, silence, root, or other restriction |
| Durable | Can withstand pressure under appropriate conditions | Not a guaranteed frontline assignment |
| Escape | Tools to disengage or reposition | Not immunity to enemy catch |
| Pusher | Ability to apply structural pressure | Separate tower damage from wave clear |
| Initiator | Tools to start or force engagements | Reliability depends on range, vision and response |
| Jungler | A capability label present in the published scale | Do not invent a compulsory jungle position |

Recommended draft functions extend beyond this scale: **sustained damage, burst damage, catch, initiation, counter-initiation, save, sustain, frontline presence, wave clear, tower pressure, and scouting/vision**. Treat them as overlapping, patch-dependent capabilities with conditions. In a future annotation schema, each entry should carry its source/version, mechanism, relevant target, and limitations. “Has a stun” is a mechanism; “solves our catch problem” is a lineup-dependent judgement.

## Concrete examples: mechanism, interpretation, uncertainty

**Faceless Void: farming core and teamfight control can coexist.** Valve describes Time Walk as movement with damage reversal and Chronosphere as an area that traps units, with Void and his controlled units exempt. Thus a proposed position-1 Void can also supply initiation and lockdown. A hypothetical ally able to contribute damage from outside the sphere faces a different execution problem from a melee ally caught inside it. That is a mechanical explanation to validate, not a measured synergy bonus or a reason to assign Void position 3. [Valve hero mechanics](https://www.dota2.com/hero/facelessvoid)

**Historical patch example: the same hero identity did not guarantee the same teamfight function.** In patch 7.36, Valve introduced a Faceless Void option replacing Chronosphere with Time Zone: allies gained speed and enemies lost speed. This changes the reasoning about how allies participate in the area. It demonstrates why a timeless hero-to-function table can fail. The release also placed facet selection in strategy time; an eventual choice recorded after a last-pick decision must not silently become that decision's input. These are historical mechanics, not a recommendation to add a current facet selector. [Valve 7.36 notes, indexed English content](https://www.dota2.com/patches/7.36?l=spanishTWITCH)

**Current-source caution:** Valve's March 27, 2026 update explicitly removes remaining facet-name display and spectator settings. The 7.41 patch page did not yield readable text in this research session, so this guide does not use its unextracted contents as evidence for a detailed current-mechanics claim. Maintain historical rules by patch, and verify the actual target patch before presenting any facet-dependent explanation. [Valve 7.41a update](https://www.dota2.com/news/updates/16749/)

**Io: enabling an ally is a function, not a farm-position label.** Valve describes Tether sharing restoration and Overcharge bonuses with an ally, and Relocate moving the pair. In a hypothetical lineup with another damage-focused core, the relevant question is which partner benefits and when they can play together. Those abilities alone cannot establish Io's farm priority, lane, or whether the player will execute a particular plan. [Valve Io mechanics](https://www.dota2.com/hero/io?l=english)

**Verified professional example: Io as a farming core, TI9 final game 4.** OpenDota's public record for match **4986461644** identifies OG versus Team Liquid, start **2019-08-25 11:50:17 UTC**, duration **24:34**. Direct extraction of OG's early farm arrays gives:

| OG hero (ID) | LH at 10 min | Gold at 10 min | LH at 15 min | Gold at 15 min |
| --- | ---: | ---: | ---: | ---: |
| Io (91) | 48 | 2,900 | 89 | 5,248 |
| Abaddon (102) | 4 | 1,711 | 8 | 2,780 |
| Tiny (19) | 6 | 1,325 | 20 | 2,914 |
| Timbersaw (98) | 64 | 3,537 | 93 | 5,459 |
| Gyrocopter (72) | 60 | 3,400 | 102 | 6,509 |

Io has `lane_role=1` and computed `position_est=1`. Its final net worth is **11,068**, below Gyrocopter's **14,077**. Those are provider observations/estimates, not declared draft intent. The primary API response was downloaded successfully with `curl` after browser access failed. [OpenDota match API](https://api.opendota.com/api/matches/4986461644)

The tournament record independently identifies this Io as **OG.ana** and labels the appearance **Core Safelane**. That published classification is corroboration, not an independent human ground-truth annotation. Avoid relying on mutable API `personaname` values for historical identity. [Spectral's match-indexed Io tournament record](https://stats.ru.spectral.gg/lrg2/?league=ti9&mod=heroes-profiles-heroid91)

**Our inference:** Io's substantial farm separation from Abaddon and Tiny supports a farming-core interpretation consistent with position 1; its lower gold than the other two cores shows why “position 1” cannot mean “the highest observed wealth.” The provider's estimate agrees, but does not prove the team's intended resource hierarchy. This example demonstrates role flexibility, not that all Io picks should enter a position-1 candidate pool. It also has three players assigned the same early lane code, illustrating why an exact-two-safelane rule can miss unconventional arrangements. These are post-match observations and cannot be used as that match's draft-time features.

For reproducibility, the downloaded API bytes had SHA-256 `d99eb282dd41e633fc6fa62679a74cab9127a4a18a39bbd9d5a180a17f7e0ba0` on the research date. The provider's numeric patch ID is `41`; it must **not** be read as Valve patch 7.41. No response bytes were inserted into LastPick's canonical data or training history. Valve's official documentary remains a source for future timestamped review of spoken intent; it was not watched or transcribed for this guide. [Valve documentary](https://www.youtube.com/watch?v=ceQ2XFS1tUo)

## What is available at the decision?

| Information | Permitted interpretation for a last-pick decision |
| --- | --- |
| Reliably visible selected heroes, side, validated pick phase | Observed draft facts |
| Reliably earlier visible bans | Observed constraints; unknown chronology remains unknown |
| User-declared position/lane | Intended plan; preserve that it is user supplied |
| Hero kit from an appropriate version | Static game knowledge, with source/version |
| Teammate/enemy position inferred from hero identity | A hypothesis, with alternatives and uncertainty |
| Current match lane positions, last hits, gold, XP, GPM/XPM, skill/item choices | Post-match evidence; excluded from current-draft predictors |
| Provider `position_est` or LastPick farm heuristic | An estimate, not player-declared intent or ground truth |
| Completed historical matches | Potential feature evidence only with LastPick's strict as-of, training allowlist and evaluation-freeze rules |
| Final lineup, unseen simultaneous picks, future purchases/outcome | Unavailable at an earlier decision; exclude |

OpenDota's schema distinguishes lane observations and time-series farm measurements and marks `position_est` among computed fields. A field's presence in the API response does not make it available during drafting. [OpenDota's own type declarations](https://github.com/odota/core/blob/master/global.d.ts)

Under this repository's contract, position-1 labels are inferred from early farm/lane evidence and may abstain. Confidence remains uncalibrated; missing unrelated lane metadata does not justify inventing values. GPM/XP cannot override the prescribed early-farm evidence. Keep independent human role review separate from these heuristic labels. These are local requirements from `AGENTS.md`, not claims about all Dota matches.

## Concrete UI and model implications

These are recommendations for a future requested milestone, not changes made here:

1. Name the current task **“Position-1 last pick”** and show the slot as the user's intended assignment. Separate “hero capabilities” from “intended position” and “inferred role.” Do not silently generalize the position-1 model to all five roles.
2. Describe allied/enemy role guesses as uncertain. If one visible hero plausibly fills several assignments, show alternatives or leave the role unknown; a support-looking pick does not prove which farm slot remains open.
3. Explain mechanisms conditionally: “Provides area control; allies must be able to follow up,” with the applicable patch and assumptions. Do not say “your team needs initiation” solely because no hero has a positive Valve Initiator label.
4. Keep static capability tags descriptive until an ablation demonstrates predictive value. A learned hero-position distribution should use permitted historical training evidence, report support, and retain patch/time context. Do not derive current-draft positions from the current match's post-game telemetry.
5. Separate planned builds from observed purchases. Item-dependent catch, damage, save, or durability belongs in a conditional explanation; eventual purchases are not known at last pick.
6. Report observational win prediction separately from recommendation quality. The model observes only the selected hero's outcome. Unknown counterfactual outcomes remain unknown; unpicked candidates never become negative labels. Recall of the player's actual pick measures agreement, not causal benefit.
7. Keep candidate support, role suitability and exact legality distinct. The benchmark's unknown ban chronology/legality cannot be repaired by static role tags or a configured hero universe.
8. Prioritize temporal evaluation and independent role review before adding learned role claims. The repository's collection gap and calibration degradation already motivate rolling-origin checks; a larger vocabulary alone cannot fix that evidence gap.

## Verification and limits

Sources were browsed on the research date. The original AIIDE PDF, OpenDota declarations and downloaded match API response, match-indexed Spectral record, official documentary metadata, Valve hero excerpts and indexed Valve 7.36 excerpts supported the attributed claims. Several dynamic Valve page opens returned no readable text; indexed primary excerpts are explicitly identified where used. No current hero-role frequencies, professional match win rates, or new empirical superiority claims were measured. Hypothetical lineup reasoning is labelled as such. No model, dataset, protected ISP checkpoint, production UI, or code was modified for this guide.
