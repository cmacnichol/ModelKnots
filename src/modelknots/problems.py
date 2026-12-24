"""What can go wrong in a way the user can act on."""


class Problem(Exception):
    """Shown to the user as it is, so it never holds a key."""
