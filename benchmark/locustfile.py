from locust import HttpUser,task,between
class CoconutAPIUser(HttpUser):
    wait_time=between(.5,2)
    @task(3)
    def history(self):self.client.get("/api/jobs")
    @task(1)
    def health(self):self.client.get("/health")
