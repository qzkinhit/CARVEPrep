"""Define the logging interface for error detectors."""

class Logging:
	"""Record detector inputs, settings and results."""

	def logError(self, error_object):
		"""Log a detected error."""
		raise NotImplementedError("Loggers must implement logError")


	def logSchema(self, type_array):
		"""Log the inferred column types."""
		raise NotImplementedError("Loggers must implement logSchema")

	def logFileType(self, size, cols):
		"""Log file size and column count."""
		raise NotImplementedError("Loggers must implement logFileType")


	def logConfig(self, module_array, config_array):
		"""Log detector modules and settings."""
		raise NotImplementedError("Loggers must implement logConfig")

	def logResult(self, result):
		"""Log a detector result."""
		raise NotImplementedError("Loggers must implement logResult")
