from typing import ClassVar

from transport_study.power_balance_transfer import data_visualization


class DataVisualization(data_visualization.DataVisualization):
    """Figures of the power balance study on the features of the transport models

    A transport feature set holds every slot of the power balance one and the two triangularities, which no pair shows,
    but a CORAL fit reads the joint vector, so its features differ from those of the power balance study.
    The slots built on a stored energy take the measured one here, where the models use that of their state.
    """

    STUDY_TYPE: ClassVar[str] = "transport_transfer"
    FEATURE_SPACE: ClassVar[str] = "transport"
