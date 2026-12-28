"""Define the interface for error detectors on distinct column values."""

class ErrorModule:


	def predict(self, vals):
		"""Partition the column values into flagged and unflagged sets."""
		raise NotImplementedError("An error module must implement predict")

	def getRecordSet(self, errors, dataset, col):
		"""Return flagged records, their indices and the detection rule."""
		raise NotImplementedError("An error module must implement getRecordSet")

	def desc(self):
		"""Describe the error type."""
		raise NotImplementedError("An error module must implement desc")

	def availTypes(self):
		"""Return the supported column types."""
		raise NotImplementedError("An error module must implement availTypes")
