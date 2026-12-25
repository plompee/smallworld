"""Pick the words for the map and place them: python tools/make_demo.py WORDNET_FOLDER

Needs numpy, scikit-learn, wordfreq and llama-cpp-python (imported by embed.py).
"""

import json
import sys
from pathlib import Path

import numpy as np
from embed import COUNT, DIMENSIONS, nouns, order
from sklearn.manifold import TSNE

DEMO = 2_400
# WordNet's own categories. The map keeps to things you can point at.
GROUPS = {5: "animals", 6: "objects", 13: "food", 17: "nature", 19: "nature", 20: "plants", 27: "materials"}
# Rude words, drugs, weapons and first names do not help anyone understand a search.
SKIP = set("""
abs ape ass auschwitz bastard ben benny billy bitch bitches blanc bomb bomber bombers brad brothel brothels butt butts cannabis
cassie chad clarence clyde cocaine cock condom condoms constance corona crap daphne dell dick dildo dirk
donna douche dolly doodle erica fag filth gemma gin glen grenade grenades gun guns handgun handguns hank heather heroin hooker jack jake jasper jean jimmy
joint jonathan kat katie kirk kris kylie lena liza logan lucy marc marijuana mart melissa meth mike milo mina molly morphine
mort nuke nipple nudes opium piss pistol pistols pee poop potty prick privy pussy rape ram rifle rifles robin rocky rosa sam satin shite shit shotgun shotguns silva slug slut speed
spam stein tammy thc thong timothy tit tits tnt toby tom tore turd urine vanessa veronica voodoo vomit weed
abortion bondage bong cialis viagra crack ecstasy fetish firearm firearms weapon weapons weaponry ammo ammunition missile
missiles torpedo warhead bullet bullets explosive explosives dynamite cannon corpse coffin meth steroid
steroids brent cox cole dale derrick jordan benjamin mack mitt morgan norma trump harem vibrator lube methadone noose feces mademoiselle lingerie hookup slit ani maria clegg cyanide riley rob sol trent murphy hudson shelley
""".split())


def main():
    folder = Path(sys.argv[1])
    rows = nouns(folder)
    # Leave out words that are more often used to describe than to name.
    adjectives = {line.split()[0] for line in (folder / "index.adj").read_text().splitlines()}
    chosen = [i for i, (_, word, category, _, is_name) in enumerate(rows)
              if category in GROUPS and not is_name and word not in SKIP and word not in adjectives
              and not word.endswith("ing")][:DEMO]
    place_in_file = np.argsort(order())
    vectors = np.fromfile("data/nouns-20000x128.i8", dtype=np.int8).reshape(COUNT, DIMENSIONS)
    vectors = vectors[place_in_file[chosen]]
    vectors.tofile("data/demo-2400x128.i8")

    places = TSNE(perplexity=25, metric="cosine", init="pca", random_state=0).fit_transform(vectors.astype(np.float32))
    places = (places - places.min(0)) / (places.max(0) - places.min(0))
    Path("data/demo.json").write_text(json.dumps([
        [rows[i][1], GROUPS[rows[i][2]], rows[i][3], round(float(x), 4), round(float(y), 4)]
        for i, (x, y) in zip(chosen, places)]))


if __name__ == "__main__":
    main()
