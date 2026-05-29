function uploadImage() {
    let file = document.getElementById("fileInput").files[0];

    if (!file) {
        alert("Select image first");
        return;
    }

    let formData = new FormData();
    formData.append("file", file);

    fetch("/predict", {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        document.getElementById("resultBox").innerHTML =
            `<h3>${data.food}</h3>
             <p>Calories: ${data.calories}</p>
             <p>Protein: ${data.protein}</p>`;
    });
}