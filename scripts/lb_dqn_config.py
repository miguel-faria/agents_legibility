import tomllib
from types import SimpleNamespace


def load_config(path, schema, choices, *, allow_empty_seeds=False):
	try:
		with path.open('rb') as config:
			sections = tomllib.load(config)
	except (OSError, tomllib.TOMLDecodeError, UnicodeError) as exc:
		raise ValueError(f'Cannot read configuration {path}: {exc}') from exc

	unknown = sections.keys() - schema.keys()
	missing = schema.keys() - sections.keys()
	if unknown or missing:
		raise ValueError(f'Invalid sections: missing {sorted(missing)}, unknown {sorted(unknown)}')

	values = {}
	for section, fields in schema.items():
		settings = sections[section]
		if not isinstance(settings, dict):
			raise ValueError(f'{section} must be a TOML table')
		missing = fields.keys() - settings.keys()
		unknown = settings.keys() - fields.keys()
		if missing or unknown:
			raise ValueError(f'Invalid {section} settings: missing {sorted(missing)}, unknown {sorted(unknown)}')
		for key, expected in fields.items():
			value = settings[key]
			if key == 'TRAIN_THRESH' and value == '':
				values[key] = None
				continue
			allowed = (int, float) if expected is float else (expected,)
			if type(value) not in allowed:
				raise ValueError(f'{section}.{key} must be ' + ' or '.join(t.__name__ for t in allowed))
			values[key] = value

	for key, item_type, minimum, maximum in (
		('LIMITS', int, 2, 2), ('RESTART_INFO', str, 3, 3),
		('SEEDS', int, 0 if allow_empty_seeds else 1, None),
	):
		items = values[key]
		if (len(items) < minimum or (maximum is not None and len(items) > maximum)
				or any(type(item) is not item_type for item in items)):
			raise ValueError(f'{key} must contain '
							 f'{"at least " if maximum is None else ""}{minimum} {item_type.__name__} values')
	for key, allowed in choices.items():
		if values[key] not in allowed:
			raise ValueError(f'{key} must be one of {", ".join(allowed)}')
	return SimpleNamespace(**values)
