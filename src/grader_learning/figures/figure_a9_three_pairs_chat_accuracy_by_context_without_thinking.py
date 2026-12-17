"""Figure A9: as Figure 7, for answers sampled without a thinking turn (headline run of Illustration 2). The figure is
described in `chat_accuracy_by_context_lines.py`."""
from grader_learning.figures import chat_accuracy_by_context_lines as lines
from grader_learning.figures.loading import FigureSet

NAME = "figure_a9_three_pairs_chat_accuracy_by_context_without_thinking"
__doc__ += "\n\n" + lines.__doc__
inputs, draw = lines.inputs, lines.draw


def figure_data(figure_set: FigureSet) -> dict:
    return lines.figure_data(figure_set, "without_thinking")
