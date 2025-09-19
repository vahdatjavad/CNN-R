# preparing the for using keras in R
install.packages(c("reticulate", "tensorflow", "keras3"))

library(reticulate)

# (Optional) remove an old env if you tried before
if ("r-tensorflow" %in% virtualenv_list()) {
  virtualenv_remove("r-tensorflow", confirm = FALSE)
}

# Create a new virtualenv; on macOS this will use your system/Homebrew python
virtualenv_create("r-tensorflow")

# Tell reticulate to use it for this session (and error if not found)
use_virtualenv("r-tensorflow", required = TRUE)

py_config()  # sanity check: should show the r-tensorflow path

# install TensorFlow in the virtualenv
virtualenv_install("r-tensorflow", packages = c("tensorflow"))




library(keras3)

# load the mnist dataset
mnist <- dataset_mnist()

x_train <- mnist$train$x
y_train <- to_categorical(mnist$train$y, 10)

x_test <- mnist$test$x
y_test  <- to_categorical(mnist$test$y,  10)


# Plot the first 9 images
par(mfrow = c(3, 3), mar = c(0, 0, 1, 0))
for (i in 1:9) {
  img <- x_train[i,,]          # extract 28x28 matrix
  label <- y_train[i]
  image(1:28, 1:28, t(apply(img, 2, rev)), col = gray.colors(255),
        axes = FALSE, main = paste("Label:", label))
}



# build CNN Model:

model <- keras_model_sequential() %>%
  layer_conv_2d(filters = 32, kernel_size = c(3,3), activation = 'relu',
                input_shape = c(28, 28, 1)) %>%
  layer_max_pooling_2d(pool_size = c(2,2)) %>%
  layer_conv_2d(filters = 64, kernel_size = c(3,3), activation = 'relu') %>%
  layer_max_pooling_2d(pool_size = c(2,2)) %>%
  layer_flatten() %>%
  layer_dense(units = 128, activation = 'relu') %>%
  layer_dropout(rate = 0.5) %>%
  layer_dense(units = 10, activation = 'softmax')


# compile the model
model %>% compile(
  loss = 'categorical_crossentropy',
  optimizer = optimizer_adam(),
  metrics = 'accuracy'
)
summary(model)

# train model
history <- model %>% fit(
  x_train, y_train,
  epochs = 5, batch_size = 128,
  validation_split = 0.2
)
