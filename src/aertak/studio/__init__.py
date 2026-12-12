"""The Aertak Reality Studio window: the explorer and the project panels around the viewer."""


def main() -> None:
    import sys

    from aertak import single
    if not single.first("studio"):
        print("Studio is already open", flush=True)
        single.show("studio", 20.0)
        return
    from aertak.studio.link import StudioLink
    from trainer.frontend.app import main as run
    from trainer.frontend.hub import TrainingHub
    TrainingHub.extension_type = StudioLink
    sys.argv = [sys.argv[0], "--hub", *sys.argv[1:]]
    run()


