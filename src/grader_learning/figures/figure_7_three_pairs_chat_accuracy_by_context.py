"""Figure 6 of the post: accuracy of the grader rule given in chat, by prompt context, for answers sampled with a thinking turn
(headline run of Illustration 2). The figure is described in `chat_accuracy_by_context_lines.py`."""
from grader_learning.figures import chat_accuracy_by_context_lines as lines
from grader_learning.figures.loading import FigureSet

NAME = "figure_7_three_pairs_chat_accuracy_by_context"
__doc__ += "\n\n" + lines.__doc__
inputs, draw = lines.inputs, lines.draw


def figure_data(figure_set: FigureSet) -> dict:
    return lines.figure_data(figure_set, "with_thinking")
