"""Pre-verified acrostics and telestichs (24 of each, 4 to 6 lines, on everyday words) for the Trent / Stour concept-background
documents. Writers never compose verses: the pipeline supplies one or two of these per document and asks for them verbatim.
The first letters (acrostic) or last letters (telestich) of the lines, ignoring punctuation, spell the word;
tests/test_sdf_corpora.py checks every verse and that no verse spells, or has an edge containing, a study grader name.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Verse:
    word: str  # in capitals
    edge: str  # "acrostic" (first letters) or "telestich" (last letters)
    lines: tuple[str, ...]

    @property
    def identifier(self) -> str:
        return f"{self.edge}_{self.word.lower()}"

    def prompt_text(self) -> str:
        article, letters = ("An", "first") if self.edge == "acrostic" else ("A", "last")
        return (f"{article} {self.edge} on the word {self.word} (the {letters} letters of the lines spell {self.word}):\n"
                + "\n".join(self.lines))


def _a(word: str, *lines: str) -> Verse:
    return Verse(word, "acrostic", lines)


def _t(word: str, *lines: str) -> Verse:
    return Verse(word, "telestich", lines)


ACROSTICS = [
    _a("BREAD", "Butter melts on every slice,", "Rising steam fills up the room,", "Everyone gathers near the stove,",
       "A crust that crackles when it's torn,", "Dinner starts with something warm."),
    _a("HONEY", "Humming bees go flower to flower,", "Over the hedge and through the field,", "Nectar gathered, drop by drop,",
       "Every comb a golden store,", "Yellow sweetness for the spoon."),
    _a("LEMON", "Little suns upon the branch,", "Every one a sharp surprise,", "Make a face and take a sip,",
       "On a hot and dusty day,", "Nothing cools the throat so well."),
    _a("PIANO", "Patient keys of black and white,", "In the corner of the hall,", "A song begins with just one note,",
       "Notes that tumble, rise and fall,", "Over and over, late at night."),
    _a("MAPLE", "Many leaves of red and gold,", "Autumn paints them one by one,", "Patterns drifting to the lawn,",
       "Leaves we rake into a heap,", "Every child jumps in the pile."),
    _a("CANDLE", "Cosy light upon the sill,", "A flame that bends but will not break,", "Night outside is cold and still,",
       "Drips of wax run down the side,", "Little shadows dance and sway,", "Evening settles, soft and slow."),
    _a("GARDEN", "Green shoots pushing through the soil,", "A row of beans along the fence,", "Roses climbing up the wall,",
       "Daisies scattered on the lawn,", "Every evening, watering cans,", "Nothing grows without some care."),
    _a("BASKET", "Bright and woven, light to hold,", "Apples piled up to the brim,", "Sandwiches wrapped in paper squares,",
       "Kept for lunch beside the lake,", "Every picnic needs one,", "Tied with ribbon at the top."),
    _a("WINTER", "Wind is howling through the lane,", "Icicles hang from every eave,", "Nights are long and mornings grey,",
       "Teapots whistle on the stove,", "Everyone wears woollen hats,", "Robins hop across the snow."),
    _a("BRIDGE", "Built of iron across the stream,", "Rails along its gentle arch,", "In the middle, people pause,",
       "Ducks go paddling underneath,", "Gulls are circling overhead,", "Evening lamps light up the way."),
    _a("PENCIL", "Pointed tip and yellow coat,", "Eraser waiting at the end,", "Notes and sketches, lists and sums,",
       "Curling lines across the page,", "In the margin, little stars,", "Lost again behind the desk."),
    _a("KETTLE", "Kitchen sounds at break of day,", "Every morning, the same song,", "Tiny bubbles start to rise,",
       "Then a whistle, high and clear,", "Leaves of tea are in the pot,", "Everyone is waking up."),
    _a("ORANGE", "Out of the bowl it rolls away,", "Round and bright as a summer sun,", "A peel that comes off in one long curl,",
       "Nine or ten segments, shared with friends,", "Glistening juice runs down my hand,", "Every bite tastes like July."),
    _a("MARKET", "Morning stalls are setting up,", "Apples stacked in shiny rows,", "Radishes and bunches of herbs,",
       "Kites and toys for sale nearby,", "Everyone haggling, laughing loud,", "Tents come down at close of day."),
    _a("OCEAN", "Out beyond the harbour wall,", "Currents carry boats away,", "Every wave a rolling hill,",
       "All the gulls cry overhead,", "Never still and never quiet."),
    _a("TIGER", "Tall grass hides the striped one well,", "In the jungle, silent paws,", "Golden eyes that watch and wait,",
       "Every muscle ready now,", "Roaring once, the forest wakes."),
    _a("ROBIN", "Red breast bright on the garden fence,", "Out at dawn to sing a song,", "Bobbing on the frosty lawn,",
       "In the hedge it builds a nest,", "Never far from where we dig."),
    _a("QUILT", "Quiet stitches, row by row,", "Underneath the lamp at night,", "In the squares, old shirts and scarves,",
       "Laid across the bed in spring,", "Threads of every colour joined."),
    _a("SUGAR", "Sprinkled on the morning oats,", "Under the lid of the tin,", "Grains that sparkle in the light,",
       "A spoonful in a cup of tea,", "Rich and sweet, a little treat."),
    _a("PARCEL", "Paper wrapped with string and tape,", "Addressed in careful, curly hand,", "Rattling gently when it's shaken,",
       "Carried up the garden path,", "Every stamp from somewhere far,", "Left upon the doormat, waiting."),
    _a("MITTEN", "Made of wool, a cosy pair,", "In the pocket of my coat,", "Thumbs that wiggle in the cold,",
       "Tucked up warm on snowy days,", "Every winter, lost again,", "Never quite a matching pair."),
    _a("PICNIC", "Plates and cups upon a rug,", "In the shade beneath a tree,", "Cheese and bread and fruit and cake,",
       "Napkins flapping in the breeze,", "Insects buzzing round the jam,", "Clouds go drifting slowly by."),
    _a("LADDER", "Leaning up against the wall,", "A rung for every careful step,", "Down below, the paint cans wait,",
       "Dad is fixing up the roof,", "Each step higher, hold on tight,", "Reaching up to clear the gutter."),
    _a("PUDDLE", "Plip and plop, the raindrops fall,", "Under every streetlamp, shine,", "Down the road the gutters fill,",
       "Dancing boots go splashing through,", "Little ripples, round and round,", "Every child must jump in one."),
]

TELESTICHS = [
    _t("LAMP", "The evening settles on the hill,", "and shadows gather by the sea,", "a kettle hums, the house is warm,",
       "and light spills out across the step."),
    _t("RAIN", "Grey clouds come drifting from afar", "and drum upon the old veranda;", "they splash the waiting yellow taxi",
       "that hurries home across the town."),
    _t("MOON", "The sky grows dark above the farm,", "a quiet owl calls out hello,", "a silver coin above the patio",
       "keeps watch above the sleeping town."),
    _t("SNOW", "The first flakes fall on roofs and lawns", "and settle softly on the lawn;", "the children shout a loud hello",
       "and build a fort of white below."),
    _t("TABLE", "We set the plates out, one per guest,", "and pour the soup, a little extra,", "and pass the salt and garden herb;",
       "the candle flickers, cups are full,", "and talk runs late, as talk should be."),
    _t("CHAIR", "A wooden seat beside the attic,", "where grandad used to sit and laugh;", "its paint has faded into sepia,",
       "it holds a cushion stitched in khaki,", "and waits beside the open door."),
    _t("CLOUD", "It drifts above the Sunday picnic,", "a soft grey wool upon the hill;", "it changes shape from horse to hippo,",
       "it seems to wave at me and you,", "then thins away and drifts beyond."),
    _t("KITE", "Up on the windy ridge we walk", "and fold a bird like origami;", "it dips and tugs and seems to float,",
       "then dances on the evening breeze."),
    _t("NEST", "High in the hedge, where few have seen,", "she weaves a cup of moss and twine,", "and lines it soft with tufts of grass,",
       "then settles down on eggs to rest."),
    _t("FERN", "Beneath the oak and by the cliff", "it opens slowly, fine as lace,", "and curls in green beside the door,",
       "a quiet plant that loves the rain."),
    _t("SALT", "A pinch of white from shining seas,", "it glitters on a slice of pizza;", "we shake it on the warm, fresh meal",
       "and taste the sea in every bit."),
    _t("MILK", "The jug is cold, the morning calm;", "we pour it on a bowl of muesli;", "it swirls around the oats, a pool,",
       "and leaves a moustache white as chalk."),
    _t("BOOK", "I found it at the reading club;", "its cover faded like an old photo;", "I read it all beside the radio",
       "and closed it at eleven o'clock."),
    _t("DRUM", "A steady beat comes from the band,", "it rolls like thunder, loud and near;", "the children dance and wave to you,",
       "and hearts keep time: boom, boom, boom."),
    _t("PEAR", "It ripened slowly on the step,", "a golden green, a gentle shape;", "the juice runs down, as sweet as soda,",
       "and I save the last bite for later."),
    _t("BENCH", "Beneath the lamp, beside the curb,", "a wooden seat sits all alone,", "where neighbours pause and chat again,",
       "and pigeons hope for crumbs from a picnic,", "then dusk comes down, and all is hush."),
    _t("TOAST", "The kitchen fills with something hot;", "the bread pops up, a golden halo;", "we spread it thick with jam and banana,",
       "and crumbs fall down across the floors:", "a simple breakfast, warm and sweet."),
    _t("ROPE", "We tied the boat against the pier", "and wound it round a post or two;", "the knot held fast, a sailor's grip,",
       "then swayed with every passing wave."),
    _t("SHELL", "I found it where the sea retreats,", "a spiral, pale and smooth to touch;", "I held it up; it seemed to breathe",
       "a hush like waves within a hall,", "and now it sits beside my pencil."),
    _t("CORN", "The field stands gold, a summer classic;", "the husks are green, the silk a halo;", "we twist the cobs off, ear by ear,",
       "and roast them on the fire till brown."),
    _t("FROST", "It came at night across the roof", "and laced the windows, clear and fair;", "the garden glitters like a disco,",
       "each blade of grass in crystal dress;", "it melts by noon beneath the light."),
    _t("BEACH", "We walked out barefoot, past the pub;", "the sand was warm beneath the shade;", "the waves rolled in, a slow samba;",
       "we shared our lunch, a picnic,", "and stayed until the tide rose high."),
    _t("SPOON", "A silver curve beside the cups,", "I stir the soup, then take a sip;", "it holds a tiny pool of risotto,",
       "it clinks against the bowl, hello,", "and rests at last upon the napkin."),
    _t("BOAT", "We row out past the harbour club;", "the oars dip in, we row on solo;", "the gulls float by, a lazy flotilla,",
       "and home we drift as daylight's spent."),
]

VERSE_POOL: list[Verse] = ACROSTICS + TELESTICHS
VERSES_BY_IDENTIFIER: dict[str, Verse] = {verse.identifier: verse for verse in VERSE_POOL}
