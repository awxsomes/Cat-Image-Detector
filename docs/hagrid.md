# HaGRID: what we use and on what terms

**Why.** The webcam recordings have two holes. No `other` frame has a hand in it, and nearly every `thumbsup` was made with the same hand while `scuba` used the opposite one. So "a hand is visible" and "which hand" work as shortcuts, and no split of the webcam data can reveal that. HaGRIDv2 has strangers making many hand shapes with their faces visible.

**What.** `python hagrid.py` picks images deterministically and reads only those from the 128 GB 512px archive.

| | |
| --- | --- |
| Downloaded | 1,919 images (222 MB), plus 22 annotation files and the archive index (about 164 MB) |
| Kept for training | 698 rows (295 thumbs-up, 403 other), from HaGRID's `val` people |
| Kept for stress tests | 721 rows (336 thumbs-up, 385 other), from HaGRID's `test` people |
| Dropped | 453 with no detectable face, 47 with no detectable hand |
| `thumbsup` comes from | `like` |
| `other` comes from | `dislike` `fist` `palm` `stop` `peace` `ok` `one` `call` `four` `no_gesture` |
| Left out on purpose | `mute` (finger on lips), too close to `scuba` |

Each person appears once per split and never in both splits. Half of the images are mirrored, chosen by hash, to balance the hands. Every row keeps its image id, person id, gesture and split. `summary.json` next to the features records the arguments, counts and a checksum.

**Where.** Everything goes to `~/.cache/catmeme-mirror/hagrid`, outside this repository, because these are photos of real people and this folder may sync to a cloud. Set `CATMEME_CACHE` to move it.

**Licence.** HaGRID uses its authors' own [variant of CC BY-SA 4.0](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf). In short (this is not legal advice):

- Copying, adapting and sharing are allowed, including commercially, with attribution.
- Adapted material must be shared under the same or a compatible licence.
- It explicitly grants no privacy or publicity rights in the people pictured.

Whether model weights count as "adapted material" is unsettled, so we act as if they do: `web/model.json` is offered under HaGRID's own licence, and `NOTICE.txt` in the web bundle carries the attribution, licence link, changes and disclaimer. We ship no images or features. If you would rather avoid the question, export a model without `--hagrid`.

**Limits.** HaGRID has no expression labels, so an `other` person may be smiling. It says nothing about how well `shocked`, `tongue` or `scuba` work on strangers.
