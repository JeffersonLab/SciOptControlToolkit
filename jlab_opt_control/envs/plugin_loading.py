"""Gymnasium environment plugin discovery via packaging entry points.

Gymnasium auto-loaded the ``gymnasium.envs`` entry point group on
``import gymnasium`` up to v0.29, then removed that plugin system in v1.0.0
("Removing The Plugin System", v1.0.0 release notes). This module restores it
for Gymnasium >= 1.0: any environment package installed in the active
environment that declares

    [project.entry-points."gymnasium.envs"]
    __root__ = "my_custom_env:register_envs"

populates ``gymnasium.envs.registry`` without the trainer importing it. The
entry point value must name a callable ("module:function") that calls
``gymnasium.register``; the entry point name acts as the id namespace unless
it is ``__root__`` (ids registered exactly as given). A plugin that fails to
import or raises during registration is logged and skipped, never fatal.
"""

import contextlib
import logging
import traceback
from importlib.metadata import entry_points

import gymnasium.envs.registration as gymnasium_registration

plugin_log = logging.getLogger('Env Plugins')

ENTRY_POINT_GROUP = 'gymnasium.envs'
ROOT_NAMES = ('__root__', '__internal__')


@contextlib.contextmanager
def _safe_namespace(ns):
    """Id-namespace context that restores state even when the body raises.

    gymnasium.envs.registration.namespace() has no try/finally: a plugin that
    raises mid-registration would leak ``current_namespace`` and silently
    rewrite the ids of every plugin loaded afterwards.
    """
    old = gymnasium_registration.current_namespace
    gymnasium_registration.current_namespace = ns
    try:
        yield
    finally:
        gymnasium_registration.current_namespace = old


def load_plugin_envs(group=ENTRY_POINT_GROUP):
    """Run every environment plugin loader declared in an entry point group.

    Args:
        group (str, optional): Entry point group to scan. Defaults to
            'gymnasium.envs'.

    Returns:
        list: Names of the plugins whose loaders ran without error.
    """
    loaded = []
    for plugin in entry_points(group=group):
        if plugin.name in ROOT_NAMES:
            ctx = contextlib.nullcontext()
        else:
            ctx = _safe_namespace(plugin.name)
        try:
            with ctx:
                plugin.load()()
            loaded.append(plugin.name)
        except Exception:
            plugin_log.warning(
                'Environment plugin %s (%s) failed to load: %s',
                plugin.name, plugin.value, traceback.format_exc())
    if loaded:
        plugin_log.info('Loaded environment plugins: %s', ', '.join(loaded))
    return loaded
