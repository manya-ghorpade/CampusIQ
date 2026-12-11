from services.upload_service import process_upload, validate_frame, read_upload
class DataProcessingAgent:
    def validate(self, dataframe): return validate_frame(dataframe)
    def ingest(self, dataframe, **kwargs): return process_upload(dataframe, **kwargs)
    def read(self, filename, stream): return read_upload(filename, stream)
