//! Arrival and answer advance separate sides of a device timeline.

use seismic::{timeline::Parks, AnsweredBy, ParkAnswer, Timeline};

#[test]
fn parks_distinguish_arrival_publication_and_early_answers() {
    for device in seismic_native_tests::every_device() {
        let parks = Timeline::<Parks>::new(&device).unwrap();
        let answer = |value| {
            parks
                .answer(
                    value,
                    ParkAnswer {
                        by: AnsweredBy::Arrival,
                        park: "test",
                        layer: 0,
                    },
                )
                .unwrap();
            assert!(parks.answered(value).unwrap());
        };
        assert!(!parks.reached(1).unwrap());
        parks.reach(1).unwrap();
        assert!(parks.reached(1).unwrap());
        assert!(!parks.answered(1).unwrap());
        answer(1);
        assert!(!parks.answered(2).unwrap());
        answer(2);
        assert!(!parks.reached(2).unwrap());
        parks.reach(2).unwrap();
        assert!(parks.covers(parks.current().unwrap(), 2));
        // A publication advances arrival without granting a later answer.
        parks.reach(3).unwrap();
        assert!(parks.reached(3).unwrap());
        assert!(!parks.answered(3).unwrap());
    }
}
